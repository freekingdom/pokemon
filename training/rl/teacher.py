"""Python JSONL client for the universal PTCG teacher (tools/teacher-worker.mjs)."""
import hashlib
import json
import pathlib
import subprocess

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_TEACHER_SOURCE_FILES = (
    _REPO_ROOT / 'training' / 'teacher.mjs',
    _REPO_ROOT / 'tools' / 'teacher-worker.mjs',
)


def teacher_fingerprint():
    """SHA-256 fingerprint of the universal teacher implementation and its RPC worker."""
    digest = hashlib.sha256()
    for path in _TEACHER_SOURCE_FILES:
        digest.update(path.read_bytes())
    return digest.hexdigest()


class _TeacherWorker:
    def __init__(self, node='node'):
        root = _REPO_ROOT
        self._process = subprocess.Popen(
            [node, str(root / 'tools' / 'teacher-worker.mjs')],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            bufsize=1,
        )
        self._serial = 0

    def _send(self, command, **fields):
        self._serial += 1
        req_id = self._serial
        request = {'requestId': req_id, 'command': command, **fields}
        self._process.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
        self._process.stdin.flush()
        return req_id

    def _recv(self, req_id):
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError('Teacher worker exited')
        response = json.loads(line)
        if response.get('requestId') != req_id:
            raise RuntimeError('Teacher worker response out of sequence')
        if 'error' in response:
            raise ValueError(response['error']['message'])
        return response['result']

    def _call(self, command, **fields):
        return self._recv(self._send(command, **fields))

    def close(self):
        process = getattr(self, '_process', None)
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._call('shutdown')
                except (BrokenPipeError, RuntimeError, ValueError, OSError):
                    pass
        finally:
            if process.stdin:
                try:
                    process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stdout:
                process.stdout.close()
            self._process = None


class TeacherClient:
    """Stateless universal teacher RPC client operating strictly on masked decision packets."""

    def __init__(self, node='node', workers=1):
        count = max(1, int(workers))
        self._workers = []
        try:
            for _ in range(count):
                self._workers.append(_TeacherWorker(node=node))
            self._process = self._workers[0]._process
            self.fingerprint = self._workers[0]._call('info')['teacherFingerprint']
            for w in self._workers[1:]:
                if w._call('info')['teacherFingerprint'] != self.fingerprint:
                    raise RuntimeError('Teacher worker fingerprint mismatch across pool')
        except Exception:
            self.close()
            raise

    def _call(self, command, **fields):
        return self._workers[0]._call(command, **fields)

    def decide(self, packet):
        return self._workers[0]._call('decide', packet=packet)

    def decide_many(self, items):
        """Batch-query teacher decisions for [(env_id, packet), ...] -> {env_id: selection}."""
        if not items:
            return {}
        if len(self._workers) == 1 or len(items) == 1:
            payload = [{'id': env_id, 'packet': packet} for env_id, packet in items]
            rows = self._workers[0]._call('decide_batch', items=payload)
            return {row['id']: row['selection'] for row in rows}
        buckets = [[] for _ in range(min(len(self._workers), len(items)))]
        for idx, (env_id, packet) in enumerate(items):
            buckets[idx % len(buckets)].append({'id': env_id, 'packet': packet})
        pending = [
            (self._workers[i], self._workers[i]._send('decide_batch', items=bucket))
            for i, bucket in enumerate(buckets)
        ]
        out = {}
        for worker, req_id in pending:
            for row in worker._recv(req_id):
                out[row['id']] = row['selection']
        return out

    def close(self):
        workers = getattr(self, '_workers', None) or []
        while workers:
            workers.pop().close()
        self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
