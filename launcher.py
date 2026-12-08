#!/usr/bin/env python3
"""Keep one foreground game server and reuse it on repeated launches."""
import argparse
import fcntl
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
GAME_DIR = ROOT / 'dist'
TITLE = '炽焰 × 祭典 · 宝可梦对战'
PORTS = range(4173, 4184)


class LocalGameHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()


def game_running(port):
    try:
        with urlopen(f'http://localhost:{port}/index.html', timeout=1) as response:
            return TITLE in response.read(4096).decode('utf-8', errors='replace')
    except (OSError, ValueError):
        return False


def start_or_reuse():
    runtime = ROOT / '.runtime'
    runtime.mkdir(exist_ok=True)
    # Hold the startup lock until a server is listening and its thread is running.
    # Simultaneous double-clicks cannot fall back to several different ports.
    with (runtime / 'launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for port in PORTS:
            if game_running(port):
                return None, None, f'http://localhost:{port}'
        for port in PORTS:
            try:
                server = ThreadingHTTPServer(('127.0.0.1', port), partial(LocalGameHandler, directory=str(GAME_DIR)))
            except OSError:
                continue
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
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
        print(f'本地游戏已启动：{url}\n请保持此终端窗口打开。关闭窗口或按 Ctrl+C 可停止游戏。\n重复打开启动文件会复用此服务，重复窗口会自动关闭。', flush=True)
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
