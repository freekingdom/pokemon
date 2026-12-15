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


class TeacherClient:
    """Stateless universal teacher RPC client operating strictly on masked decision packets."""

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
        try:
            self.fingerprint = self._call('info')['teacherFingerprint']
        except Exception:
            self.close()
            raise

    def _call(self, command, **fields):
        self._serial += 1
        req_id = self._serial
        request = {'requestId': req_id, 'command': command, **fields}
        self._process.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError('Teacher worker exited')
        response = json.loads(line)
        if response.get('requestId') != req_id:
            raise RuntimeError('Teacher worker response out of sequence')
        if 'error' in response:
            raise ValueError(response['error']['message'])
        return response['result']

    def decide(self, packet):
        return self._call('decide', packet=packet)

    def decide_many(self, items):
        """Batch-query teacher decisions for [(env_id, packet), ...] -> {env_id: selection}."""
        if not items:
            return {}
        payload = [{'id': env_id, 'packet': packet} for env_id, packet in items]
        rows = self._call('decide_batch', items=payload)
        return {row['id']: row['selection'] for row in rows}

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

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
