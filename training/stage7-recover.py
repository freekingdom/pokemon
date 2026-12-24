"""Install the Stage7 teacher transport patch and resume the existing AutoDL run."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from hashlib import sha256

PATCH = r'''"""Python JSONL client for the universal PTCG teacher (tools/teacher-worker.mjs)."""
import hashlib
import json
import pathlib
import subprocess
import sys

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


class _TeacherDisconnected(RuntimeError):
    """The worker did not deliver a complete JSONL response."""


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
        try:
            self._process.stdin.write(json.dumps(request, ensure_ascii=False) + '\n')
            self._process.stdin.flush()
        except ConnectionError as exc:
            raise self._disconnected() from exc
        return req_id

    def _disconnected(self):
        try:
            code = self._process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            code = 'unknown'
        return _TeacherDisconnected(f'Teacher worker exited (pid={self._process.pid}, returncode={code})')

    def _recv(self, req_id):
        try:
            line = self._process.stdout.readline()
        except ConnectionError as exc:
            raise self._disconnected() from exc
        if not line.endswith('\n'):
            raise self._disconnected()
        response = json.loads(line)
        if response.get('requestId') != req_id:
            raise RuntimeError('Teacher worker response out of sequence')
        if 'error' in response:
            raise ValueError(response['error']['message'])
        return response['result']

    def _call(self, command, **fields):
        return self._recv(self._send(command, **fields))

    def close(self, *, graceful=True):
        process = getattr(self, '_process', None)
        if process is None:
            return
        try:
            if graceful and process.poll() is None:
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
        self._node = node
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

    def _retry(self, index, command, fields, error):
        # Teacher decisions are stateless. Replay only the interrupted request,
        # once, without advancing an environment or switching opponent policy.
        print(f'{error} worker={index} command={command}, retrying once', file=sys.stderr, flush=True)
        self._workers[index].close(graceful=False)
        worker = _TeacherWorker(node=self._node)
        self._workers[index] = worker
        if index == 0:
            self._process = worker._process
        if worker._call('info')['teacherFingerprint'] != self.fingerprint:
            raise RuntimeError('Teacher worker fingerprint mismatch on restart')
        return worker._call(command, **fields)

    def decide(self, packet):
        try:
            return self._workers[0]._call('decide', packet=packet)
        except _TeacherDisconnected as exc:
            return self._retry(0, 'decide', {'packet': packet}, exc)

    def decide_many(self, items):
        """Batch-query teacher decisions for [(env_id, packet), ...] -> {env_id: selection}."""
        if not items:
            return {}
        buckets = [[] for _ in range(min(len(self._workers), len(items)))]
        for idx, (env_id, packet) in enumerate(items):
            buckets[idx % len(buckets)].append({'id': env_id, 'packet': packet})
        pending = []
        out = {}
        for i, bucket in enumerate(buckets):
            try:
                req_id = self._workers[i]._send('decide_batch', items=bucket)
            except _TeacherDisconnected as exc:
                rows = self._retry(i, 'decide_batch', {'items': bucket}, exc)
                out.update((row['id'], row['selection']) for row in rows)
            else:
                pending.append((i, req_id))
        for i, req_id in pending:
            try:
                rows = self._workers[i]._recv(req_id)
            except _TeacherDisconnected as exc:
                rows = self._retry(i, 'decide_batch', {'items': buckets[i]}, exc)
            out.update((row['id'], row['selection']) for row in rows)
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
'''.encode('utf-8')
ORIGINAL = '886f8b92ee236cc3371cc966153606048c2345cf7c62d7f1683c0172deb1ef79'


def install(root):
    path = root / 'training/rl/teacher.py'
    source = path.read_bytes()
    if source == PATCH:
        return
    if sha256(source).hexdigest() != ORIGINAL:
        raise SystemExit('teacher.py 版本与原 Stage7 不一致，未覆盖。')
    compile(PATCH, str(path), 'exec')
    backup = path.with_suffix('.py.before-recovery')
    if not backup.exists():
        with backup.open('xb') as out:
            out.write(source)
    if backup.read_bytes() != source:
        raise SystemExit('已有不一致的备份，未覆盖。')
    tmp = path.with_suffix(f'.py.{os.getpid()}.tmp')
    with tmp.open('xb') as out:
        out.write(PATCH)
    tmp.replace(path)
    print('已备份并更新教师客户端。')


def training_process(root, run, job):
    # The PID printed by nohup is normally bash, not the Python trainer.
    parent = Path('/proc') / str(job)
    def argv(path):
        return (path / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
    try:
        args = argv(parent)
        if args[1:] == ['stage7.sh', 'resume'] and Path(args[0]).name == 'bash':
            children = (parent / 'task' / str(job) / 'children').read_text().split()
            if len(children) != 1:
                raise SystemExit('无法唯一识别训练子进程，未切换。')
            proc = parent.parent / children[0]
        else:
            proc = parent
        args = argv(proc)
        if (not Path(args[0]).name.startswith('python') or
                args[1:5] != ['-m', 'training.train_ppo', '--train', '--resume'] or
                args[6:] != ['--device', 'cuda', '--envs', '6'] or
                (proc / 'cwd').resolve(strict=True) != root or
                (root / args[5]).resolve() != run / 'latest.pt'):
            raise SystemExit('PID 与本目录的 6 并行续训任务不匹配，未切换。')
        return int(proc.name), (proc / 'stat').read_text().split()[21]
    except (OSError, IndexError, UnicodeError) as exc:
        raise SystemExit(f'无法核实 PID {job}，未切换。{exc}')


def switch_after_update(root, run, job):
    pid, started = training_process(root, run, job)
    manifest = json.loads((run / 'manifest.json').read_text())
    cfg = manifest['config']
    if cfg['envs'] != 6 or not manifest.get('runId'):
        raise SystemExit('运行配置与预期不符，未切换。')
    # A full metrics record in stdout follows both the atomic checkpoint
    # replacement and the closing of metrics.jsonl and episodes.jsonl.
    with (run.parent / 'stage7-train.log').open('rb') as log:
        log.seek(0, os.SEEK_END)
        print('等待下一个完整更新，期间保留当前训练。按 Ctrl+C 可取消等待。', flush=True)
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            pos = log.tell()
            line = log.readline()
            if not line.endswith(b'\n'):
                log.seek(pos)
                if not Path(f'/proc/{pid}').exists():
                    raise SystemExit('原训练已退出，请检查日志。')
                time.sleep(0.25)
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(row, dict) or 'policy_loss' not in row:
                continue
            progress = row['progress']
            if progress['runId'] != manifest['runId']:
                raise SystemExit('日志中的任务编号不匹配，未切换。')
            if progress['steps'] >= cfg['total_steps']:
                raise SystemExit('已达到目标，保留原进程完成评测。')
            if cfg['eval_every'] and progress['updates'] % cfg['eval_every'] == 0:
                print('当前更新需要评测，等评测后的下一次更新。', flush=True)
                continue
            if training_process(root, run, job) != (pid, started):
                raise SystemExit('训练进程已变化，未切换。')
            print(f"已保存 {progress['steps']} 步，正在切换到 20 并行。", flush=True)
            os.kill(pid, signal.SIGTERM)
            for _ in range(300):
                if not Path(f'/proc/{job}').exists() and not Path(f'/proc/{pid}').exists():
                    return
                time.sleep(0.1)
            raise SystemExit('原进程尚未完全退出，未重复启动，请检查进程。')
    raise SystemExit('等待更新超时，保留原进程。')


def resume(base, job=None):
    root = base / 'pokemon-stage7'
    run = base / 'stage7-run'
    for file in (root / 'stage7.sh', run / 'latest.pt', run / 'self_play_pool/anchor.pt'):
        if not file.is_file() or not file.stat().st_size:
            raise SystemExit(f'缺少 {file}，未启动。')
    with (base / '.stage7-resume.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('续训任务正在运行，请勿重复启动。')
        pattern = 'training[.]train_ppo|[s]tage7[.]sh (train|resume)'
        if job is not None:
            pid, _ = training_process(root, run, job)
            active = subprocess.run(['pgrep', '-f', pattern], capture_output=True, text=True)
            if active.returncode or set(map(int, active.stdout.split())) != {job, pid}:
                raise SystemExit('进程列表与指定任务不匹配，保留原进程。')
            install(root)
            switch_after_update(root, run, job)
        status = subprocess.run(['pgrep', '-af', pattern])
        if status.returncode == 0:
            raise SystemExit('已有训练进程，未改动文件，请勿重复启动。')
        if status.returncode != 1:
            raise SystemExit('无法确认进程状态，未启动。')
        install(root)
        env = dict(os.environ, PYTHON=sys.executable, RUN_DIR=str(run), ENVS_OVERRIDE='20')
        log = base / 'stage7-train.log'
        with log.open('ab') as stream:
            proc = subprocess.Popen(['bash', 'stage7.sh', 'resume'], cwd=root, env=env,
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True, pass_fds=(lock.fileno(),))
        print(f'已提交断点续训 PID {proc.pid}，并行环境 20。请检查日志 {log} 和更新步数。')
        return proc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage7 教师补丁和 20 并行断点续训')
    parser.add_argument('--restore-20', type=int, metavar='PID', help='在指定 6 并行任务的完整更新后切回 20')
    resume(Path(__file__).resolve().parent, parser.parse_args().restore_20)
