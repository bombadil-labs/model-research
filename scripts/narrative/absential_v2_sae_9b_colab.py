"""Launch Sub-Experiment 1A (`absential_v2_sae_9b.py`) on Google Colab GPU via `lsx.core.colab`.

Wrap invocations in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
    python scripts/narrative/absential_v2_sae_9b_colab.py --gpu auto
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job

SCRIPT = ROOT / "scripts/narrative/absential_v2_sae_9b.py"
GRID = ROOT / "research/narrative/prompts/absential_v2.json"
OUT_DIR = ROOT / "research/narrative/results/scale_revisit_9b_27b/absential_sae_9b"


def resolve_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    if token.strip():
        return token.strip()
    try:
        proc = subprocess.run(
            ["bash", "-ic", 'printf "%s" "${HF_TOKEN:-${HUGGINGFACE_API_KEY:-}}"'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Absential v2 Gemma Scope 9B-IT SAE Dissection on Colab")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--gpu", default="auto", choices=["auto", "L4", "A100", "G4", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = resolve_hf_token()
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    remote_out = "/content/out_absential_sae_9b"
    script_args = [
        "--model", args.model,
        "--grid", "/content/absential_v2.json",
        "--out-dir", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
    ]
    downloads = [
        (f"{remote_out}/absential_v2_sae_9b_summary.json", OUT_DIR / "absential_v2_sae_9b_summary.json"),
        (f"{remote_out}/checkpoint_L20_it.json", OUT_DIR / "checkpoint_L20_it.json"),
        (f"{remote_out}/checkpoint_L23_pt.json", OUT_DIR / "checkpoint_L23_pt.json"),
        (f"{remote_out}/checkpoint_L24_pt.json", OUT_DIR / "checkpoint_L24_pt.json"),
        (f"{remote_out}/checkpoint_L31_it.json", OUT_DIR / "checkpoint_L31_it.json"),
    ]

    gpu_order = ["L4", "A100", "G4", "H100"] if args.gpu == "auto" else [args.gpu]
    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            time.sleep(20 * attempt)
        for gpu_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path("/tmp/colab-lsx-absential-sae-9b.json"),
            )
            print(f"[colab] Launching Absential v2 SAE 9B ({args.model}) on {gpu_choice} -> {OUT_DIR}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name="lsx-abs2-sae-9b",
                    uploads=[(GRID, "/content/absential_v2.json")],
                    downloads=downloads,
                    remote_env=remote_env,
                    script_args=script_args,
                    stream_output=True,
                )
                break
            except Exception as e:
                last_err = e
                if "HTTP 503" in str(e):
                    print(f"[colab] {gpu_choice} 503 capacity error; trying next GPU...", flush=True)
                    continue
                raise
        if res is not None:
            break
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
