"""Persistent, sequential MLIP inference in a separate Python environment."""

import json
import math
import queue
import subprocess
import threading
from pathlib import Path


class MLIPSession:
    """One model in one process. Use as a context manager or call close()."""

    def __init__(
        self,
        model_class: str,
        model_file: str,
        model_path: str,
        conda_env_path: str,
        cpu_or_gpu: str = "gpu",
    ):
        model_class = model_class.lower()
        model = Path(model_path).expanduser() / model_file
        python = Path(conda_env_path).expanduser() / "bin" / "python"
        if (
            model_class == "sevennet"
            or model_class == "sevenn"
            or model_class == "7net"
            or model_class == "7n"
        ):
            self._proc = None
        pass


"""
    def __init__(self, backend, env_path, model, *, device="cpu", threads=None,
                 startup_timeout=900, request_timeout=1800):
        if backend not in {"sevennet", "uma", "orbmol"}:
            raise ValueError("backend must be sevennet, uma or orbmol")
        if threads is not None and (not isinstance(threads, int) or threads < 1):
            raise ValueError("threads must be a positive integer")
        for timeout in (startup_timeout, request_timeout):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("timeouts must be finite and positive (seconds)")
        python = Path(env_path).expanduser() / "bin" / "python"
        if not python.is_file():
            raise FileNotFoundError(python)
        if backend != "uma":
            model = Path(model).expanduser().resolve()
            if not model.is_file():
                raise FileNotFoundError(model)
            if backend == "orbmol" and model.suffix == ".safetensors":
                raise ValueError("Use the converted .ckpt with orb-models==0.5.5")
        config = dict(backend=backend, model=str(model), device=device, threads=threads)
        worker = Path(__file__).with_name("_mlip_worker.py")
        self._lock = threading.RLock()
        self._timeout = request_timeout
        self._closed = False
        self._replies = queue.Queue()
        # stderr is inherited, not piped: logs are visible and cannot fill a pipe.
        self._proc = subprocess.Popen(
            [str(python), "-u", str(worker), json.dumps(config)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            if self._receive(startup_timeout).get("ready") is not True:
                raise RuntimeError("Unexpected MLIP worker startup reply")
        except BaseException:
            self.close()
            raise

    @property
    def pid(self):
        return self._proc.pid

    def _read(self):
        try:
            for line in self._proc.stdout:
                self._replies.put(line)
        finally:
            self._replies.put(None)

    def _receive(self, timeout):
        try:
            line = self._replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"MLIP worker {self.pid} timed out after {timeout}s") from None
        if line is None:
            raise RuntimeError(f"MLIP worker {self.pid} exited without replying; check stderr")
        reply = json.loads(line)
        if "error" in reply:
            raise _WorkerError(reply["error"])
        return reply

    def _request(self, molecule, op, **options):
        payload = dict(op=op, symbols=[a.AtomicSymbol for a in molecule.AtomsList],
                       positions=[[float(x) for x in a.Coordinates] for a in molecule.AtomsList],
                       charge=int(molecule.FormalCharge), spin=int(molecule.Multiplicity),
                       **options)
        message = json.dumps(payload, allow_nan=False)
        with self._lock:
            if self._closed:
                raise RuntimeError("ModelSession is closed")
            try:
                self._proc.stdin.write(message  "\n")
                self._proc.stdin.flush()
                return self._receive(self._timeout)
            except _WorkerError:
                raise  # Request completed with an error; protocol is still in sync.
            except BaseException:
                self.close()  # Never mistake a late reply for the next result.
                raise

    def single_point(self, molecule):
        return self._request(molecule, "single_point")

    def optimise(self, molecule, *, fmax=0.05, max_steps=300, update=False):
        if not math.isfinite(fmax) or fmax <= 0 or not isinstance(max_steps, int) or max_steps < 0:
            raise ValueError("Expected positive finite fmax and nonnegative integer max_steps")
        result = self._request(molecule, "optimise", fmax=fmax, max_steps=max_steps)
        if update and result["converged"]:
            import numpy as np
            positions = np.asarray(result["positions_A"], dtype=float)
            if positions.shape != (len(molecule.AtomsList), 3) or not np.isfinite(positions).all():
                raise ValueError("Invalid coordinates from MLIP worker")
            for atom, xyz in zip(molecule.AtomsList, positions):
                atom.Coordinates = xyz.copy()
        return result

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._proc.stdin.close()  # EOF asks the worker to exit.
            except BrokenPipeError:
                pass
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._reader.join()
            self._proc.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

class _WorkerError(RuntimeError):
    pass
#"""
