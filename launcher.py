#!/usr/bin/env python3
"""Serve the game locally; reuse an already running copy on the same port."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen
import sys
import webbrowser

GAME_DIR = Path(__file__).resolve().parent / 'dist'
TITLE = '炽焰 × 祭典 · 宝可梦对战'

class LocalGameHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

def main():
    for port in range(4173, 4184):
        url = f'http://localhost:{port}'
        try:
            with urlopen(url + '/index.html', timeout=1) as response:
                existing = response.read(4096).decode('utf-8', errors='replace')
            if TITLE in existing:
                print(f'游戏已在运行：{url}', flush=True)
                webbrowser.open(url)
                return
        except Exception:
            pass
        try:
            server = ThreadingHTTPServer(('127.0.0.1', port), partial(LocalGameHandler, directory=str(GAME_DIR)))
        except OSError:
            continue
        print(f'本地游戏已启动：{url}\n请保持此终端窗口打开。关闭窗口或按 Ctrl+C 可停止游戏。', flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\n游戏服务已停止。')
        finally:
            server.server_close()
        return
    print('本地端口暂时被占用，请关闭其他游戏启动窗口后重试。', file=sys.stderr)
    raise SystemExit(1)

if __name__ == '__main__':
    main()
