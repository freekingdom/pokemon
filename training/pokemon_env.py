"""Dependency-free Python bridge to the existing Node rules engine.

Turn-based, multi-player API with dynamic legal actions, not a Gymnasium Env.
Only observations returned by the engine should enter a policy's features.
"""
import json
import pathlib
import subprocess


class PokemonEnv:
    def __init__(self, size=1, max_steps=1000, max_turns=200, node="node"):
        root = pathlib.Path(__file__).resolve().parents[1]
        self._process = subprocess.Popen(
            [node, str(root / "tools" / "training-env.mjs")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            encoding="utf-8", bufsize=1,
        )
        self._serial = 0
        try:
            self._call("configure", options={"size": size, "maxSteps": max_steps, "maxTurns": max_turns})
        except Exception:
            self.close()
            raise

    def _call(self, command, **fields):
        self._serial += 1
        request = {"requestId": self._serial, "command": command, **fields}
        self._process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("Training worker exited")
        response = json.loads(line)
        if response.get("requestId") != self._serial:
            raise RuntimeError("Training worker response is out of sequence")
        if "error" in response:
            raise ValueError(response["error"]["message"])
        return response["result"]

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
