"""Launch Experiment B (`brand_tribalism.py`) on Google Colab GPU via `lsx.core.colab`.

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/relational_posture/brand_tribalism_colab.py \\
          --model google/gemma-2-9b-it \\
          --tag g9b_it \\
          --gpu L4 \\
          --sae-repo google/gemma-scope-9b-it-res \\
          --sae-file-l31 layer_31/width_16k/average_l0_43/params.npz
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

SCRIPT = ROOT / "scripts/relational_posture/brand_tribalism.py"
HELPER_RP = ROOT / "scripts/relational_posture/relational_posture.py"
HELPER_FS = ROOT / "scripts/relational_posture/factual_scorer.py"
GRID = ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json"
OUT_ROOT = ROOT / "research/relational-posture/results/brand_tribalism"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Experiment B (Brand Tribalism vs. Self-Consistency) on Colab GPU")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="L4", choices=["auto", "L4", "G4", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--sae-repo", default="")
    ap.add_argument("--sae-file-l31", default="")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=5400.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_bt_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/brand_tribalism_v1.json",
        "--out", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--batch-size", str(args.batch_size),
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    if args.sae_repo and args.sae_file_l31:
        script_args.extend(["--sae-repo", args.sae_repo, "--sae-file-l31", args.sae_file_l31])

    uploads = [
        (HELPER_RP, "/content/relational_posture.py"),
        (HELPER_FS, "/content/factual_scorer.py"),
        (GRID, "/content/brand_tribalism_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/stage1_checkpoint.json", out_dir / "stage1_checkpoint.json"),
        (f"{remote_out}/stage2_checkpoint.json", out_dir / "stage2_checkpoint.json"),
        (f"{remote_out}/generations_brand_tribalism.jsonl", out_dir / "generations_brand_tribalism.jsonl"),
    ]
    if args.sae_repo and args.sae_file_l31:
        downloads.append((f"{remote_out}/stage3_checkpoint.json", out_dir / "stage3_checkpoint.json"))

    packages = ["bitsandbytes"] if args.quantization == "nf4" else []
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
                config_path=pathlib.Path(f"/tmp/colab-lsx-bt-{args.tag}.json"),
            )
            print(f"[colab] Launching Experiment B ({args.model}) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-bt-{args.tag}",
                    packages=packages,
                    uploads=uploads,
                    downloads=downloads,
                    remote_env=remote_env,
                    script_args=script_args,
                    stream_output=True,
                )
                break
            except Exception as e:
                last_err = e
                msg = str(e)
                if "HTTP 503" in msg or "Allocation refused" in msg or "Connection was lost" in msg:
                    print(f"[colab] {gpu_choice} transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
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
