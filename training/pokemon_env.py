"""Dependency-free Python bridge to the existing Node rules engine.

Turn-based, multi-player API with dynamic legal actions, not a Gymnasium Env.
Only observations returned by the engine should enter a policy's features.
"""
import json
import pathlib
import subprocess


class PokemonEnv:
    def __init__(self, size=1, max_steps=1000, max_turns=200, node="node", *, root_resources=False):
        root = pathlib.Path(__file__).resolve().parents[1]
        worker = "training-root-resource-env.mjs" if root_resources else "training-env.mjs"
        self._process = subprocess.Popen(
            [node, str(root / "tools" / worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            encoding="utf-8", bufsize=1,
        )
        self._serial = 0
        try:
            self._call("configure", options={"size": size, "maxSteps": max_steps, "maxTurns": max_turns})
        except Exception:
            self.close()
            raise

    def _send(self, command, **fields):
        self._serial += 1
        request = {"requestId": self._serial, "command": command, **fields}
        self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self._process.stdin.flush()
        return self._serial

    def _recv(self, expected_id):
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("Training worker exited")
        response = json.loads(line)
        if response.get("requestId") != expected_id:
            raise RuntimeError("Training worker response is out of sequence")
        if "error" in response:
            raise ValueError(response["error"]["message"])
        return response["result"]

    def _call(self, command, **fields):
        return self._recv(self._send(command, **fields))

    def reset(self, seed=1, decks=None, first=None, env_id=0):
        options = {"seed": seed}
        if decks is not None:
            options["decks"] = decks
        if first is not None:
            options["first"] = first
        return self._call("reset", envId=env_id, options=options)

    def step(self, selection, env_id=0):
        return self._call("step", envId=env_id, selection=selection)

    def observe(self, env_id=0):
        return self._call("observe", envId=env_id)

    def final_view(self, seat, env_id=0):
        return self._call("final_view", envId=env_id, seat=seat)

    def truncate(self, reason="policy_loop", env_id=0):
        return self._call("truncate", envId=env_id, reason=reason)

    def baseline(self, kind="random", env_id=0):
        return self._call("baseline", envId=env_id, kind=kind)

    def batch_reset(self, **options):
        return self._call("batch_reset", options=options)

    def batch_step(self, commands):
        return self._call("batch_step", commands=commands)

    def catalog(self):
        return self._call("catalog")

    def close(self):
        process = getattr(self, "_process", None)
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._call("shutdown")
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


class ParallelPokemonEnv:
    """One Node worker process per environment slot for multi-core local rollouts."""

    def __init__(self, size=1, max_steps=1000, max_turns=200, node="node", *, root_resources=False):
        if not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive integer")
        self._workers = []
        try:
            for _ in range(size):
                self._workers.append(
                    PokemonEnv(size=1, max_steps=max_steps, max_turns=max_turns,
                               node=node, root_resources=root_resources)
                )
        except Exception:
            self.close()
            raise

    def _worker(self, env_id):
        if not isinstance(env_id, int) or not 0 <= env_id < len(self._workers):
            raise ValueError("Unknown envId")
        return self._workers[env_id]

    def reset(self, seed=1, decks=None, first=None, env_id=0):
        return self._worker(env_id).reset(seed=seed, decks=decks, first=first, env_id=0)

    def step(self, selection, env_id=0):
        return self._worker(env_id).step(selection, env_id=0)

    def step_many(self, items):
        pending = [(env_id, self._worker(env_id)._send("step", envId=0, selection=selection))
                   for env_id, selection in items]
        return {env_id: self._worker(env_id)._recv(req_id) for env_id, req_id in pending}

    def baseline_many(self, items):
        pending = [(env_id, self._worker(env_id)._send("baseline", envId=0, kind=kind))
                   for env_id, kind in items]
        return {env_id: self._worker(env_id)._recv(req_id) for env_id, req_id in pending}

    def observe(self, env_id=0):
        return self._worker(env_id).observe(env_id=0)

    def final_view(self, seat, env_id=0):
        return self._worker(env_id).final_view(seat, env_id=0)

    def truncate(self, reason="policy_loop", env_id=0):
        return self._worker(env_id).truncate(reason=reason, env_id=0)

    def baseline(self, kind="random", env_id=0):
        return self._worker(env_id).baseline(kind=kind, env_id=0)

    def catalog(self):
        return self._workers[0].catalog()

    def close(self):
        while self._workers:
            self._workers.pop().close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
