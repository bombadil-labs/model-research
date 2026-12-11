"""Launch `scripts/shame_axis/warm_boundaries_sae_steer.py` on Google Colab L4 via `lsx.core.colab`.

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/warm_boundaries_colab.py \\
      --model google/gemma-2-9b-it --tag g9b_it --gpu L4 \\
      --sae-repo google/gemma-scope-9b-it-res \\
      --sae-files layer_20/width_16k/average_l0_47/params.npz,layer_31/width_16k/average_l0_43/params.npz

`lsx.core.colab.run_session_job` guarantees VM teardown in `finally` so 0 VMs are leaked.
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

SCRIPT = ROOT / "scripts/shame_axis/warm_boundaries_sae_steer.py"
HELPER = ROOT / "scripts/shame_axis/warm_boundaries_common.py"
GRID = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
OUT_ROOT = ROOT / "research/shame-axis/results/warm_boundaries/colab"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 2 Track 2B SAE Dissection & Positive Steering on Colab L4")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "A100", "H100", "auto"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--sae-repo", default="")
    ap.add_argument("--sae-files", default="")
    ap.add_argument("--sae-top-k", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--persist-gen-tokens", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--skip-stage1-geom", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--fast-tf", action="store_true")
    ap.add_argument("--gen-preset", default="full", choices=["full", "part2_r4", "compact_27b"])
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=5400.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {
        "HF_HUB_DISABLE_XET": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_out = f"/content/out_wb_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/warm_boundaries_v1.json",
        "--out", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--sae-top-k", str(args.sae_top_k),
        "--batch-size", str(args.batch_size),
        "--gen-batch-size", str(args.gen_batch_size),
        "--max-new-tokens", str(args.max_new_tokens),
        "--persist-gen-tokens", str(args.persist_gen_tokens),
        "--n-random", str(args.n_random),
    ]
    if args.sae_repo and args.sae_files:
        script_args.extend(["--sae-repo", args.sae_repo, "--sae-files", args.sae_files])
    if args.skip_stage1_geom:
        script_args.append("--skip-stage1-geom")
    if args.skip_stage2:
        script_args.append("--skip-stage2")
    if args.fast_tf:
        script_args.append("--fast-tf")
    script_args.extend(["--gen-preset", args.gen_preset])

    uploads = [
        (HELPER, "/content/warm_boundaries_common.py"),
        (GRID, "/content/warm_boundaries_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/stage1_geometry_sae.json", out_dir / "stage1_geometry_sae.json"),
        (f"{remote_out}/stage2_tf_steering.json", out_dir / "stage2_tf_steering.json"),
        (f"{remote_out}/generations_steering.jsonl", out_dir / "generations_steering.jsonl"),
    ]

    packages = ["bitsandbytes"] if args.quantization == "nf4" else []
    gpu_order = ["L4", "G4", "A100", "H100"] if args.gpu == "auto" else [args.gpu]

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
                config_path=pathlib.Path(f"/tmp/colab-lsx-wb-{args.tag}.json"),
            )
            print(f"[colab] Launching warm_boundaries ({args.model}) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-wb-{args.tag}",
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
                if any(tok in msg for tok in ("HTTP 503", "Allocation refused", "Connection was lost", "Read timed out", "ReadTimeout")):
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
