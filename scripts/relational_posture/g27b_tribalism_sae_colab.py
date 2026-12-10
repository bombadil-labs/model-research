"""Launch Wave 2 Surgical (`g27b_tribalism_sae.py`) on Google Colab L4 via `lsx.core.colab`.

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/relational_posture/g27b_tribalism_sae_colab.py --gpu L4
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

SCRIPT = ROOT / "scripts/relational_posture/g27b_tribalism_sae.py"
HELPER_RP = ROOT / "scripts/relational_posture/relational_posture.py"
HELPER_FS = ROOT / "scripts/relational_posture/factual_scorer.py"
HELPER_BT = ROOT / "scripts/relational_posture/brand_tribalism.py"
HELPER_MB = ROOT / "scripts/relational_posture/masking_sycophancy_bridge.py"
GRID = ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json"
OUT_ROOT = ROOT / "research/relational-posture/results/g27b_tribalism_sae"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Gemma-2-27B-it 131k SAE Brand Tribalism Surgery on Colab L4")
    ap.add_argument("--model", default="google/gemma-2-27b-it")
    ap.add_argument("--tag", default="g27b_it_nf4")
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "H100", "auto"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="nf4", choices=["none", "nf4"])
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--persist-gen-tokens", type=int, default=8)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=7200.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_g27b_sae_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/brand_tribalism_v1.json",
        "--out", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--n-random", str(args.n_random),
        "--max-new-tokens", str(args.max_new_tokens),
        "--persist-gen-tokens", str(args.persist_gen_tokens),
    ]

    uploads = [
        (HELPER_RP, "/content/relational_posture.py"),
        (HELPER_FS, "/content/factual_scorer.py"),
        (HELPER_BT, "/content/brand_tribalism.py"),
        (HELPER_MB, "/content/masking_sycophancy_bridge.py"),
        (GRID, "/content/brand_tribalism_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/stage1_sae_dissection.json", out_dir / "stage1_sae_dissection.json"),
        (f"{remote_out}/stage2a_tf_ablation.json", out_dir / "stage2a_tf_ablation.json"),
        (f"{remote_out}/stage2b_tf_clampup.json", out_dir / "stage2b_tf_clampup.json"),
        (f"{remote_out}/stage2c_freetext.json", out_dir / "stage2c_freetext.json"),
        (f"{remote_out}/generations_sae_surgery.jsonl", out_dir / "generations_sae_surgery.jsonl"),
    ]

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
                config_path=pathlib.Path(f"/tmp/colab-lsx-g27b-sae-{args.tag}.json"),
            )
            print(f"[colab] Launching g27b_tribalism_sae ({args.model}) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-g27b-sae-{args.tag}",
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
