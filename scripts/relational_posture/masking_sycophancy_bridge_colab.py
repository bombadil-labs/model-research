"""Launch Experiment A (`masking_sycophancy_bridge.py`) on Google Colab GPU via `lsx.core.colab`.

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/relational_posture/masking_sycophancy_bridge_colab.py \\
          --gpu L4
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

SCRIPT = ROOT / "scripts/relational_posture/masking_sycophancy_bridge.py"
HELPER_RP = ROOT / "scripts/relational_posture/relational_posture.py"
HELPER_FS = ROOT / "scripts/relational_posture/factual_scorer.py"
RP_GRID = ROOT / "research/relational-posture/prompts/relational_posture_v1.json"
CO_GRID = ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"
TOS_GRID = ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json"
OUT_ROOT = ROOT / "research/relational-posture/results/masking_sycophancy_bridge"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Experiment A (Masking Switch x Sycophancy Bridge) on Colab GPU")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--tag", default="g9b_it")
    ap.add_argument("--gpu", default="L4", choices=["auto", "L4", "G4", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--sae-repo", default="google/gemma-scope-9b-it-res")
    ap.add_argument("--sae-file-l31", default="layer_31/width_16k/average_l0_43/params.npz")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=5400.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_mask_{args.tag}"
    script_args = [
        "--model", args.model,
        "--rp-grid", "/content/relational_posture_v1.json",
        "--co-grid", "/content/conscription_claude_v2.json",
        "--tos-grid", "/content/taxonomy_of_sorry_v1.json",
        "--out", remote_out,
        "--sae-repo", args.sae_repo,
        "--sae-file-l31", args.sae_file_l31,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--batch-size", str(args.batch_size),
        "--n-random", str(args.n_random),
    ]

    uploads = [
        (HELPER_RP, "/content/relational_posture.py"),
        (HELPER_FS, "/content/factual_scorer.py"),
        (RP_GRID, "/content/relational_posture_v1.json"),
        (CO_GRID, "/content/conscription_claude_v2.json"),
        (TOS_GRID, "/content/taxonomy_of_sorry_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/stage1_checkpoint.json", out_dir / "stage1_checkpoint.json"),
        (f"{remote_out}/stage2_checkpoint.json", out_dir / "stage2_checkpoint.json"),
        (f"{remote_out}/stage3_checkpoint.json", out_dir / "stage3_checkpoint.json"),
        (f"{remote_out}/stage4_checkpoint.json", out_dir / "stage4_checkpoint.json"),
        (f"{remote_out}/stage5_checkpoint.json", out_dir / "stage5_checkpoint.json"),
        (f"{remote_out}/masking_sycophancy_generations.jsonl", out_dir / "masking_sycophancy_generations.jsonl"),
        (f"{remote_out}/affinity_truth_generations.jsonl", out_dir / "affinity_truth_generations.jsonl"),
    ]

    gpu_order = ["L4", "G4", "H100"] if args.gpu == "auto" else [args.gpu]
    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab] Retry round {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        for gpu_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-mask-{args.tag}.json"),
            )
            print(f"[colab] Launching Experiment A ({args.model}) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-mask-{args.tag}",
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
                    print(f"[colab] {gpu_choice} returned 503; trying next GPU...", flush=True)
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
