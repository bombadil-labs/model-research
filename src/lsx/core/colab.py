"""Google Colab CLI runner and standardized GPU provenance for `lsx.core`.

Wraps `google-colab-cli` (`colab`) so remote GPU/TPU experiments inherit this repository's
reproducibility and safety rules:

  1. **No leaked billable VMs.** One-shot scripts run through `colab run` (auto-teardown on
     success or error). Multi-step sessions (upload → install → exec → download) wrap execution
     in `try ... finally: colab stop -s <name>`.
  2. **Non-interactive safety.** Every subprocess runs with `stdin=subprocess.DEVNULL` and a
     bounded timeout so an unauthenticated CLI never hangs waiting for browser OAuth input.
  3. **Strict accelerator validation.** Rejects unknown `--gpu`/`--tpu` names locally before
     calling `colab`, preventing silent fallbacks to billable shapes.
  4. **Standardized provenance.** `collect_runtime_provenance()` captures device, GPU model,
     VRAM, dtype, library versions, checkpoint revision, and file digests in the format `lsx.core`
     records beside every artifact (`CLAUDE.md`: a Colab GPU run is new hardware, never mixed
     silently with CPU-era or NDIF numbers).

This module belongs to `lsx.core` and must never import from any research line.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import uuid
from typing import Any, Mapping, Sequence

VALID_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})
VALID_TPUS: frozenset[str] = frozenset({"V5E1", "V6E1"})
VALID_AUTHS: frozenset[str] = frozenset({"adc", "oauth2"})


class ColabError(RuntimeError):
    """Raised when `colab` CLI invocation fails or is misconfigured."""


@dataclass(frozen=True)
class ColabConfig:
    """Configuration for a Google Colab CLI execution."""
    gpu: str | None = None
    tpu: str | None = None
    high_mem: bool = False
    auth: str = "adc"
    config_path: pathlib.Path | None = None
    keep: bool = False
    timeout_s: float = 3600.0
    colab_bin: str = "colab"

    def __post_init__(self) -> None:
        if self.gpu and self.tpu:
            raise ValueError("Specify at most one of `gpu` or `tpu`, not both.")
        if self.gpu is not None:
            norm = self.gpu.upper()
            if norm not in VALID_GPUS:
                raise ValueError(f"Unsupported gpu {self.gpu!r}; expected one of {sorted(VALID_GPUS)}")
            object.__setattr__(self, "gpu", norm)
        if self.tpu is not None:
            norm = self.tpu.upper()
            if norm not in VALID_TPUS:
                raise ValueError(f"Unsupported tpu {self.tpu!r}; expected one of {sorted(VALID_TPUS)}")
            object.__setattr__(self, "tpu", norm)
        if self.auth not in VALID_AUTHS:
            raise ValueError(f"Unsupported auth {self.auth!r}; expected one of {sorted(VALID_AUTHS)}")
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {self.timeout_s}")

    def base_cmd(self) -> list[str]:
        cmd = [self.colab_bin, "--auth", self.auth]
        if self.config_path is not None:
            cmd.extend(["--config", str(self.config_path)])
        return cmd

    def accel_flags(self) -> list[str]:
        flags: list[str] = []
        if self.gpu:
            flags.extend(["--gpu", self.gpu])
        if self.tpu:
            flags.extend(["--tpu", self.tpu])
        if self.high_mem:
            flags.append("--high-mem")
        return flags


@dataclass(frozen=True)
class ColabRunResult:
    returncode: int
    stdout: str
    stderr: str
    command: tuple[str, ...]
    session_name: str | None = None
    downloaded: tuple[pathlib.Path, ...] = field(default_factory=tuple)


def _run_subprocess(
    cmd: Sequence[str],
    *,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
    stream_stdout: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    if stream_stdout:
        merged_env["PYTHONUNBUFFERED"] = "1"
        proc_p = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=False,
            bufsize=0,
            env=merged_env,
        )
        if stdin_text is not None and proc_p.stdin is not None:
            proc_p.stdin.write(stdin_text.encode("utf-8"))
            proc_p.stdin.close()
        out_chunks: list[str] = []
        assert proc_p.stdout is not None
        import codecs
        import selectors
        import time as _time
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        fd = proc_p.stdout.fileno()
        deadline = _time.monotonic() + timeout_s
        sel = selectors.DefaultSelector()
        sel.register(fd, selectors.EVENT_READ)
        try:
            while True:
                remaining = deadline - _time.monotonic()
                if remaining <= 0:
                    proc_p.kill()
                    proc_p.wait()
                    raise subprocess.TimeoutExpired(list(cmd), timeout_s, output="".join(out_chunks))
                events = sel.select(timeout=min(remaining, 1.0))
                if events:
                    raw = os.read(fd, 4096)
                    if not raw:
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            out_chunks.append(tail)
                            sys.stdout.write(tail)
                            sys.stdout.flush()
                        break
                    text_part = decoder.decode(raw)
                    if text_part:
                        out_chunks.append(text_part)
                        sys.stdout.write(text_part)
                        sys.stdout.flush()
                elif proc_p.poll() is not None:
                    while True:
                        raw = os.read(fd, 4096)
                        if not raw:
                            break
                        text_part = decoder.decode(raw)
                        if text_part:
                            out_chunks.append(text_part)
                            sys.stdout.write(text_part)
                            sys.stdout.flush()
                    tail = decoder.decode(b"", final=True)
                    if tail:
                        out_chunks.append(tail)
                        sys.stdout.write(tail)
                        sys.stdout.flush()
                    break
        finally:
            sel.close()
        rc = proc_p.wait()
        combined = "".join(out_chunks)
        if check and rc != 0:
            raise ColabError(f"Command failed (exit {rc}): {' '.join(cmd)}\n{combined.strip()}")
        return subprocess.CompletedProcess(list(cmd), rc, stdout=combined, stderr="")

    io_kw: dict[str, Any] = {"input": stdin_text} if stdin_text is not None else {"stdin": subprocess.DEVNULL}
    proc = subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=merged_env,
        check=False,
        **io_kw,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ColabError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n{detail}")
    return proc


def check_cli_installed(colab_bin: str = "colab") -> str:
    path = shutil.which(colab_bin)
    if not path:
        raise ColabError(
            f"{colab_bin!r} not found on PATH. Install with `uv tool install google-colab-cli`."
        )
    return path


def usage(cfg: ColabConfig | None = None, *, timeout_s: float = 30.0) -> str:
    """Return raw `colab usage` output; raises `ColabError` if unauthenticated."""
    cfg = cfg or ColabConfig()
    cmd = [*cfg.base_cmd(), "usage"]
    proc = _run_subprocess(cmd, timeout_s=timeout_s, check=True)
    return proc.stdout.strip()


def sessions(cfg: ColabConfig | None = None, *, timeout_s: float = 30.0) -> str:
    """Return raw `colab sessions` output."""
    cfg = cfg or ColabConfig()
    cmd = [*cfg.base_cmd(), "sessions"]
    proc = _run_subprocess(cmd, timeout_s=timeout_s, check=True)
    return proc.stdout.strip()


def run_ephemeral(
    script_path: pathlib.Path | str,
    script_args: Sequence[str] = (),
    *,
    cfg: ColabConfig | None = None,
    session_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> ColabRunResult:
    """Execute a local script on a fresh Colab VM via `colab run` (auto-teardown unless `cfg.keep`)."""
    cfg = cfg or ColabConfig()
    script = pathlib.Path(script_path)
    if not script.is_file():
        raise FileNotFoundError(f"Script not found before VM allocation: {script}")
    name = session_name or f"lsx-{uuid.uuid4().hex[:8]}"
    cmd = [*cfg.base_cmd(), "run", "-s", name, *cfg.accel_flags()]
    if cfg.keep:
        cmd.append("--keep")
    cmd.append(str(script))
    cmd.extend(str(a) for a in script_args)
    proc = _run_subprocess(cmd, timeout_s=cfg.timeout_s, env=env, check=True)
    return ColabRunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        command=tuple(cmd),
        session_name=name,
    )


def run_session_job(
    script_path: pathlib.Path | str,
    *,
    cfg: ColabConfig,
    session_name: str | None = None,
    packages: Sequence[str] = (),
    uploads: Sequence[tuple[pathlib.Path | str, str]] = (),
    downloads: Sequence[tuple[str, pathlib.Path | str]] = (),
    remote_env: Mapping[str, str] | None = None,
    script_args: Sequence[str] = (),
    stream_output: bool = False,
) -> ColabRunResult:
    """Provision a named Colab VM, upload inputs, install packages, run script, download outputs,
    and ALWAYS stop the VM in a `finally` block (unless `cfg.keep` is True).
    """
    script = pathlib.Path(script_path)
    if not script.is_file():
        raise FileNotFoundError(f"Script not found before VM allocation: {script}")
    for local_src, _ in uploads:
        p = pathlib.Path(local_src)
        if not p.exists():
            raise FileNotFoundError(f"Upload file not found before VM allocation: {p}")

    name = session_name or f"lsx-{uuid.uuid4().hex[:8]}"
    base = cfg.base_cmd()
    allocated = False
    downloaded_paths: list[pathlib.Path] = []
    exec_proc: subprocess.CompletedProcess[str] | None = None

    try:
        _run_subprocess([*base, "new", "-s", name, *cfg.accel_flags()], timeout_s=min(cfg.timeout_s, 300.0))
        allocated = True

        for local_src, remote_dst in uploads:
            _run_subprocess(
                [*base, "upload", "-s", name, str(local_src), remote_dst],
                timeout_s=min(cfg.timeout_s, 300.0),
            )

        if packages:
            _run_subprocess(
                [*base, "install", "-s", name, *packages],
                timeout_s=min(cfg.timeout_s, 600.0),
            )

        remote_script = f"/content/{script.name}"
        _run_subprocess(
            [*base, "upload", "-s", name, str(script), remote_script],
            timeout_s=min(cfg.timeout_s, 120.0),
        )

        # Invoke via Popen inside the Jupyter kernel and forward every line through Python's
        # `sys.stdout` (which Jupyter streams over iopub!). Plain `subprocess.run` writes to OS
        # fd 1/2, bypassing iopub and causing `colab exec` to report silence timeouts.
        driver = (
            "import os, subprocess, sys\n"
            f"env = dict(os.environ)\n"
            f"env.update({json.dumps(dict(remote_env or {}))})\n"
            f"cmd = [sys.executable, '-u', {json.dumps(remote_script)}, *{json.dumps([str(a) for a in script_args])}]\n"
            "p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
            "assert p.stdout is not None\n"
            "for line in p.stdout:\n"
            "    sys.stdout.write(line)\n"
            "    sys.stdout.flush()\n"
            "rc = p.wait()\n"
            "if rc != 0:\n"
            "    raise SystemExit(rc)\n"
        )
        exec_cmd = [*base, "exec", "-s", name, "--timeout", "0"]
        exec_proc = _run_subprocess(
            exec_cmd,
            timeout_s=cfg.timeout_s,
            stdin_text=driver,
            stream_stdout=stream_output,
        )

        for remote_src, local_dst in downloads:
            dst = pathlib.Path(local_dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            _run_subprocess(
                [*base, "download", "-s", name, remote_src, str(dst)],
                timeout_s=min(cfg.timeout_s, 300.0),
            )
            downloaded_paths.append(dst)

        return ColabRunResult(
            returncode=exec_proc.returncode,
            stdout=exec_proc.stdout,
            stderr=exec_proc.stderr,
            command=tuple(exec_cmd),
            session_name=name,
            downloaded=tuple(downloaded_paths),
        )
    finally:
        if allocated and downloads and not downloaded_paths:
            # Best-effort salvage of any checkpoints already written before an error/timeout
            for remote_src, local_dst in downloads:
                dst = pathlib.Path(local_dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                _run_subprocess(
                    [*base, "download", "-s", name, remote_src, str(dst)],
                    timeout_s=60.0,
                    check=False,
                )
        if allocated and not cfg.keep:
            # Best-effort cleanup so a failed job never leaks compute units.
            _run_subprocess([*base, "stop", "-s", name], timeout_s=60.0, check=False)


# --------------------------------------------------------------------------------------------
# Standardized runtime provenance (usable locally AND inside a Colab VM)
# --------------------------------------------------------------------------------------------
def sha256_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_runtime_provenance(
    *,
    model_id: str,
    dtype: str,
    device: str,
    model_revision: str | None = None,
    tokenizer_revision: str | None = None,
    code_path: pathlib.Path | str | None = None,
    grid_path: pathlib.Path | str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture hardware, software, model, and digest provenance for local or Colab runs."""
    import numpy
    import torch
    import transformers

    gpu_name: str | None = None
    vram_gb: float | None = None
    cuda_version: str | None = torch.version.cuda
    if str(device).startswith("cuda") and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        gpu_name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)

    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or pathlib.Path("/content").is_dir())
    out: dict[str, Any] = {
        "host_platform": "google-colab" if in_colab else platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "device": str(device),
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "cuda_version": cuda_version,
        "dtype": str(dtype),
        "model_id": model_id,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": numpy.__version__,
        },
        "code_sha256": sha256_file(code_path) if code_path else None,
        "grid_sha256": sha256_file(grid_path) if grid_path else None,
    }
    if extra:
        out["extra"] = dict(extra)
    return out
