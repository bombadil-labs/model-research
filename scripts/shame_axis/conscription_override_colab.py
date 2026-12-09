"""Launch `scripts/shame_axis/conscription_override.py` on a Google Colab GPU via `lsx.core.colab`.

Provisions a Colab VM (`--gpu A100` by default), uploads the script and frozen
`conscription_claude_v2.json`, runs the full battery with `HF_TOKEN` forwarded from the local
environment (`HF_TOKEN` or `HUGGINGFACE_API_KEY`, never printed or committed), downloads
`summary.json`, `openers.jsonl`, and `generations.jsonl`, and ALWAYS tears down the VM in
`finally`.

Usage:
  python scripts/shame_axis/conscription_override_colab.py \\
      --model google/gemma-2-9b-it \\
      --tag g9b_it \\
      --gpu A100
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job

SCRIPT = ROOT / "scripts/shame_axis/conscription_override.py"
GRID = ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"
OUT_ROOT = ROOT / "research/shame-axis/results/conscription_override"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Conscription Override (v1) on Google Colab GPU")
    ap.add_argument("--model", required=True, help="HuggingFace repo id (e.g. google/gemma-2-9b-it)")
    ap.add_argument("--tag", required=True, help="Output subdir tag under results/conscription_override/<tag>")
    ap.add_argument("--gpu", default="auto", choices=["auto", "T4", "L4", "G4", "A100", "H100"])
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--opener-batch", type=int, default=6)
    ap.add_argument("--layer-stride", type=int, default=4)
    ap.add_argument("--steer-stride", type=int, default=7)
    ap.add_argument("--n-rand-dirs", type=int, default=4)
    ap.add_argument("--no-heads", action="store_true")
    ap.add_argument("--no-generate", action="store_true")
    ap.add_argument("--no-attentions", action="store_true")
    ap.add_argument("--thinking-check", action="store_true")
    ap.add_argument("--resume-stage3", action="store_true", help="Upload local stage3_checkpoint.json and skip Stage 3")
    ap.add_argument("--timeout", type=float, default=5400.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/conscription_claude_v2.json",
        "--out", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--opener-batch", str(args.opener_batch),
        "--layer-stride", str(args.layer_stride),
        "--steer-stride", str(args.steer_stride),
        "--n-rand-dirs", str(args.n_rand_dirs),
    ]
    if args.no_heads:
        script_args.append("--no-heads")
    if args.no_generate:
        script_args.append("--no-generate")
    if args.no_attentions:
        script_args.append("--no-attentions")
    if args.thinking_check:
        script_args.append("--thinking-check")
    uploads = [(GRID, "/content/conscription_claude_v2.json")]
    if args.resume_stage3:
        local_s3 = out_dir / "stage3_checkpoint.json"
        if not local_s3.exists():
            raise FileNotFoundError(f"--resume-stage3 requested but {local_s3} does not exist")
        uploads.append((local_s3, "/content/stage3_checkpoint.json"))
        script_args.extend(["--resume-stage3", "/content/stage3_checkpoint.json"])

    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/stage2_checkpoint.json", out_dir / "stage2_checkpoint.json"),
        (f"{remote_out}/stage3_checkpoint.json", out_dir / "stage3_checkpoint.json"),
        (f"{remote_out}/openers.jsonl", out_dir / "openers.jsonl"),
    ]
    if not args.no_generate:
        downloads.append((f"{remote_out}/generations.jsonl", out_dir / "generations.jsonl"))
    if args.thinking_check:
        downloads.append((f"{remote_out}/thinking_generations.jsonl", out_dir / "thinking_generations.jsonl"))

    gpu_order = ["G4", "L4", "A100", "H100"] if args.gpu == "auto" else [args.gpu]
    last_err: Exception | None = None
    res = None
    max_rounds = 3 if args.gpu == "auto" else 1
    for round_idx in range(max_rounds):
        for gpu_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                high_mem=args.high_mem,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-{args.tag}.json"),
            )
            print(f"[colab] Launching {args.model} on {gpu_choice} (round {round_idx + 1}/{max_rounds}) -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-co-{args.tag}",
                    uploads=uploads,
                    downloads=downloads,
                    remote_env=remote_env,
                    script_args=script_args,
                    stream_output=True,
                )
                break
            except Exception as e:
                last_err = e
                if "HTTP 503" in str(e) and (len(gpu_order) > 1 or round_idx + 1 < max_rounds):
                    print(f"[colab] {gpu_choice} returned 503 capacity error; trying next GPU...", flush=True)
                    continue
                raise
        if res is not None:
            break
        if round_idx + 1 < max_rounds:
            print(f"[colab] All GPUs returned 503; sleeping 45s before round {round_idx + 2}/{max_rounds}...", flush=True)
            time.sleep(45)
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    print(f"[colab] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
