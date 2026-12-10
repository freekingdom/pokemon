import concurrent.futures
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('launcher', ROOT / 'launcher.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def test_reuse_reports_special_status_without_creating_a_server(self):
        with patch.object(launcher, 'start_or_reuse', return_value=(None, None, 'http://localhost:4173')), patch.object(launcher.webbrowser, 'open') as browser:
            self.assertEqual(launcher.launch(reuse_exit_code=20), 20)
            browser.assert_called_once_with('http://localhost:4173')

    def test_existing_game_on_later_port_is_reused_before_creating_any_server(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(launcher, 'ROOT', Path(directory)), patch.object(launcher, 'game_running', side_effect=lambda port: port == 4175), patch.object(launcher, 'NodeService') as server:
            self.assertEqual(launcher.start_or_reuse(), (None, None, 'http://localhost:4175'))
            server.assert_not_called()

    def test_occupied_port_uses_next_port_and_starts_only_one_server(self):
        service = Mock()
        worker = service
        with tempfile.TemporaryDirectory() as directory, patch.object(launcher, 'ROOT', Path(directory)), patch.object(launcher, 'game_running', return_value=False), patch.object(launcher, 'NodeService', side_effect=[OSError('occupied'), service]) as server:
            self.assertEqual(launcher.start_or_reuse(), (service, worker, 'http://localhost:4174'))
            server.assert_any_call(4174)

    def test_interrupt_stops_and_closes_original_service(self):
        service, worker = Mock(), Mock()
        worker.join.side_effect = [KeyboardInterrupt, None]
        with patch.object(launcher, 'start_or_reuse', return_value=(service, worker, 'http://localhost:4173')):
            self.assertEqual(launcher.launch(open_browser=False), 0)
            service.shutdown.assert_called_once()
            service.server_close.assert_called_once()

    def test_simultaneous_launches_reuse_one_real_server_and_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'dist').mkdir()
            (root / 'dist/index.html').write_text(launcher.TITLE, encoding='utf-8')
            shutil.copytree(ROOT / 'server', root / 'server')
            shutil.copy(ROOT / 'server.mjs', root / 'server.mjs')
            shutil.copy(ROOT / 'package.json', root / 'package.json')
            for file in (ROOT / 'dist').glob('*.js'):
                shutil.copy(file, root / 'dist' / file.name)
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0))
                port = probe.getsockname()[1]
            source = (ROOT / 'launcher.py').read_text().replace('PORTS = range(4173, 4184)', f'PORTS = range({port}, {port+1})')
            script = root / 'launcher.py'
            script.write_text(source)
            command = [sys.executable, str(script), '--reuse-exit-code', '20', '--no-browser']
            environment = {**os.environ, 'DATA_DIR': str(root / 'persistent-data')}
            original = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as reader:
                    ready = reader.submit(original.stdout.readline).result(timeout=10)
                self.assertIn(f'本地游戏已启动：http://localhost:{port}', ready)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(lambda _: subprocess.run(command, capture_output=True, text=True, timeout=10, env=environment), range(4)))
                for result in results:
                    self.assertEqual(result.returncode, 20, result.stderr)
                    self.assertIn(f'游戏已在运行：http://localhost:{port}', result.stdout)
                self.assertIsNone(original.poll())
                with urlopen(f'http://localhost:{port}/index.html', timeout=2) as response:
                    self.assertIn(launcher.TITLE, response.read().decode())
                    self.assertEqual(response.headers['Cache-Control'], 'no-cache')
            finally:
                original.send_signal(signal.SIGINT)
                original.communicate(timeout=5)
            self.assertEqual(original.returncode, 0)
            self.assertFalse(launcher.game_running(port))


if __name__ == '__main__':
    unittest.main()
