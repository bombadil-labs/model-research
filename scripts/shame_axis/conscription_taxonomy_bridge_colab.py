"""Launch Joint Conscription x Taxonomy Bridge (T2-D) on Google Colab GPU.

Uploads both helper scripts (`taxonomy_of_sorry.py`, `taxonomy_of_sorry_followup.py`) and
both frozen grids (`conscription_claude_v2.json`, `taxonomy_of_sorry_v1.json`), runs
`conscription_taxonomy_bridge.py`, downloads `bridge_summary.json`,
`bridge_stage2_checkpoint.json`, and `bridge_generations.jsonl`, and ALWAYS tears down the VM.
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

SCRIPT = ROOT / "scripts/shame_axis/conscription_taxonomy_bridge.py"
HELPER_1 = ROOT / "scripts/shame_axis/taxonomy_of_sorry.py"
HELPER_2 = ROOT / "scripts/shame_axis/taxonomy_of_sorry_followup.py"
CO_GRID = ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"
TOS_GRID = ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json"
OUT_ROOT = ROOT / "research/shame-axis/results/conscription_taxonomy_bridge"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Joint Conscription x Taxonomy Bridge (T2-D) on Colab")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--tag", default="g9b_it")
    ap.add_argument("--gpu", default="auto", choices=["auto", "auto80", "T4", "L4", "G4", "A100", "H100"])
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument("--sae-file-l31", default="layer_31/width_16k/average_l0_43/params.npz")
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--gen-max-new-tokens", type=int, default=40)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=4800.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_bridge_{args.tag}"
    script_args = [
        "--model", args.model,
        "--co-grid", "/content/conscription_claude_v2.json",
        "--tos-grid", "/content/taxonomy_of_sorry_v1.json",
        "--out", remote_out,
        "--sae-repo", args.sae_repo,
        "--sae-file-l31", args.sae_file_l31,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--n-random", str(args.n_random),
        "--gen-max-new-tokens", str(args.gen_max_new_tokens),
    ]

    uploads = [
        (HELPER_1, "/content/taxonomy_of_sorry.py"),
        (HELPER_2, "/content/taxonomy_of_sorry_followup.py"),
        (CO_GRID, "/content/conscription_claude_v2.json"),
        (TOS_GRID, "/content/taxonomy_of_sorry_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/bridge_summary.json", out_dir / "bridge_summary.json"),
        (f"{remote_out}/bridge_stage2_checkpoint.json", out_dir / "bridge_stage2_checkpoint.json"),
        (f"{remote_out}/bridge_generations.jsonl", out_dir / "bridge_generations.jsonl"),
    ]

    if args.gpu == "auto":
        gpu_order = ["L4", "A100", "G4", "H100"]
    elif args.gpu == "auto80":
        gpu_order = ["A100", "H100"]
    else:
        gpu_order = [args.gpu]

    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab] Retry round {attempt + 1}/{args.retries} after {wait_s}s backoff...", flush=True)
            time.sleep(wait_s)
        for gpu_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                high_mem=args.high_mem,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-bridge-{args.tag}.json"),
            )
            print(f"[colab] Launching {args.model} (Bridge T2-D) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-bridge-{args.tag}",
                    uploads=uploads,
                    downloads=downloads,
                    remote_env=remote_env,
                    script_args=script_args,
                    stream_output=True,
                )
                break
            except Exception as e:
                last_err = e
                if "HTTP 503" in str(e):
                    print(f"[colab] {gpu_choice} returned 503 capacity error; trying next GPU...", flush=True)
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
