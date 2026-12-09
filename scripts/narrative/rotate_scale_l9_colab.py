"""Launch Sub-Experiment 1B (`rotate_scale_l9.py`) on Google Colab GPU via `lsx.core.colab`.

Wrap invocations in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
    python scripts/narrative/rotate_scale_l9_colab.py --model google/gemma-2-9b-it --tag g9b_it --gpu auto
  python scripts/colab_slot.py --max-slots 2 -- \\
    python scripts/narrative/rotate_scale_l9_colab.py --model google/gemma-2-27b-it --tag g27b_it --gpu L4 --quantization nf4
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

SCRIPT = ROOT / "scripts/narrative/rotate_scale_l9.py"
GRID = ROOT / "research/narrative/prompts/holonic_v2_rotated.json"
OUT_ROOT = ROOT / "research/narrative/results/scale_revisit_9b_27b/rotate_l9"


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
    ap = argparse.ArgumentParser(description="Run rotate Operator & Law L9 Scale Test on Colab")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="auto", choices=["auto", "L4", "A100", "G4", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--ridge", type=float, default=10.0)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=5400.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = resolve_hf_token()
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_rotate_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/holonic_v2_rotated.json",
        "--out-dir", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--ridge", str(args.ridge),
        "--lam", str(args.lam),
    ]
    downloads = [
        (f"{remote_out}/rotate_scale_l9_summary.json", out_dir / "rotate_scale_l9_summary.json"),
        (f"{remote_out}/stage2_selector_l9_checkpoint.json", out_dir / "stage2_selector_l9_checkpoint.json"),
    ]
    packages = ("bitsandbytes",) if args.quantization != "none" else ()
    gpu_order = ["L4", "A100"] if args.gpu == "auto" else [args.gpu]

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
                config_path=pathlib.Path(f"/tmp/colab-lsx-rotate-{args.tag}.json"),
            )
            print(f"[colab] Launching rotate L9 ({args.model}, quant={args.quantization}) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-rotl9-{args.tag}",
                    packages=packages,
                    uploads=[(GRID, "/content/holonic_v2_rotated.json")],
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
