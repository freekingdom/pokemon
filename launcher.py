#!/usr/bin/env python3
"""Keep one foreground game server and reuse it on repeated launches."""
import argparse
import fcntl
import json
import select
import shutil
import subprocess
from pathlib import Path
import sys
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
GAME_DIR = ROOT / 'dist'
TITLE = '宝可梦对战'
PORTS = range(4173, 4184)


class NodeService:
    """A child process shares this Terminal; it never opens another window."""
    def __init__(self, port):
        node = shutil.which('node')
        if not node:
            raise RuntimeError('本地服务需要 Node.js 22.13 或更新版本，请安装后重新启动。')
        version = subprocess.check_output([node, '--version'], text=True).strip().lstrip('v').split('.')
        if tuple(map(int, version[:2])) < (22, 13):
            raise RuntimeError('SQLite 存储需要 Node.js 22.13 或更新版本，请升级后重新启动。')
        self.process = subprocess.Popen([node, str(ROOT / 'server.mjs'), str(port)],
                                        stdout=subprocess.PIPE, text=True)
        ready, _, _ = select.select([self.process.stdout], [], [], 120)
        message = self.process.stdout.readline().strip() if ready else ''
        if message != f'ROOM_SERVER_READY {port}':
            self.shutdown()
            self.server_close()
            raise OSError('本地端口被占用或服务无法启动。')

    def join(self):
        self.process.wait()

    def shutdown(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def server_close(self):
        self.process.stdout.close()


def game_running(port):
    try:
        with urlopen(f'http://localhost:{port}/api/health', timeout=1) as response:
            data = json.load(response)
            return isinstance(data, dict) and data.get('service') == 'pokemon-duel-rooms'
    except (OSError, ValueError):
        return False


def start_or_reuse():
    runtime = ROOT / '.runtime'
    runtime.mkdir(exist_ok=True)
    # Hold the startup lock until the single room service is listening.
    # Simultaneous double-clicks cannot fall back to several different ports.
    with (runtime / 'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for port in PORTS:
            if game_running(port):
                return None, None, f'http://localhost:{port}'
        for port in PORTS:
            try:
                server = NodeService(port)
            except OSError:
                continue
            worker = server
            return server, worker, f'http://localhost:{port}'
    raise RuntimeError('本地端口暂时被占用，请关闭其他游戏启动窗口后重试。')


def launch(reuse_exit_code=0, open_browser=True):
    if not (GAME_DIR / 'index.html').is_file():
        raise RuntimeError('找不到 dist/index.html，请保持游戏文件夹完整。')
    server, worker, url = start_or_reuse()
    if server is None:
        print(f'游戏已在运行：{url}，复用原来的服务窗口。', flush=True)
        if open_browser:
            webbrowser.open(url)
        return reuse_exit_code
    try:
        print(f'本地游戏已启动：{url}\n两个浏览器打开同一地址即可创建／加入房间。\n请保持此终端窗口打开。关闭窗口或按 Ctrl+C 可停止游戏。\n重复打开启动文件会复用此服务，重复窗口会自动关闭。', flush=True)
        if open_browser:
            webbrowser.open(url)
        worker.join()
    except KeyboardInterrupt:
        print('\n游戏服务已停止。')
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-exit-code', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    try:
        return launch(args.reuse_exit_code, not args.no_browser)
    except (OSError, RuntimeError) as error:
        print(f'启动未完成：{error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
