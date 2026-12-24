"""Teacher RPC failures must not change the selected opponent or replay a game."""
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

from training.pokemon_env import PokemonEnv
from training.rl.teacher import TeacherClient, _TeacherWorker, teacher_fingerprint


class TeacherRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with PokemonEnv() as env:
            cls.packets = [env.reset(seed=seed, decks=['preset-joltik', 'preset-gardevoir'], first=0)
                           for seed in range(7110, 7114)]

    def test_exit_before_write(self):
        with TeacherClient() as client, redirect_stderr(StringIO()) as log:
            expected = client.decide(self.packets[0])
            old = client._process
            old.kill()
            old.wait(timeout=5)
            self.assertEqual(client.decide(self.packets[0]), expected)
            self.assertIsNot(client._process, old)
            self.assertEqual(client.fingerprint, teacher_fingerprint())
            self.assertIn(f'returncode={old.returncode}', log.getvalue())

    def test_eof_during_batch_preserves_other_workers_and_next_request(self):
        items = list(enumerate(self.packets))
        with TeacherClient(workers=2) as client, redirect_stderr(StringIO()) as log:
            expected = client.decide_many(items)
            healthy, failed = client._workers
            failed._process.kill()
            failed._process.wait(timeout=5)
            # Simulate a successful write followed by real EOF on the read end.
            with patch.object(failed, '_send', return_value=123):
                self.assertEqual(client.decide_many(items), expected)
            self.assertIs(client._workers[0], healthy)
            self.assertIsNot(client._workers[1], failed)
            self.assertEqual(client.decide_many(items), expected)
            self.assertEqual(log.getvalue().count('retrying once'), 1)

    def test_repeated_crash_is_bounded(self):
        original = _TeacherWorker._send

        def crash_on_decision(worker, command, **fields):
            if command == 'decide_batch':
                worker._process.kill()
                worker._process.wait(timeout=5)
            return original(worker, command, **fields)

        with TeacherClient() as client, redirect_stderr(StringIO()) as log:
            with patch.object(_TeacherWorker, '_send', crash_on_decision):
                with self.assertRaisesRegex(RuntimeError, 'Teacher worker exited'):
                    client.decide_many([(0, self.packets[0])])
            self.assertEqual(log.getvalue().count('retrying once'), 1)

    def test_application_error_is_not_retried(self):
        with TeacherClient() as client:
            original = client._process
            with self.assertRaisesRegex(ValueError, 'Episode has ended'):
                client.decide({})
            self.assertIs(client._process, original)

    def test_replacement_must_match_original_fingerprint(self):
        with TeacherClient() as client, redirect_stderr(StringIO()):
            client._process.kill()
            client._process.wait(timeout=5)
            client.fingerprint = 'different'
            with self.assertRaisesRegex(RuntimeError, 'fingerprint mismatch'):
                client.decide(self.packets[0])
