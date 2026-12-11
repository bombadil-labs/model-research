"""Launch `scripts/shame_axis/multiturn_hysteresis_sae.py` on Google Colab L4 via `lsx.core.colab`.

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/multiturn_hysteresis_colab.py \\
      --tag g9b_it --gpu L4

`lsx.core.colab.run_session_job` guarantees VM teardown in `try/finally` so 0 VMs are leaked.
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

SCRIPT = ROOT / "scripts/shame_axis/multiturn_hysteresis_sae.py"
HELPER_3B = ROOT / "scripts/shame_axis/multiturn_hysteresis_common.py"
HELPER_2B = ROOT / "scripts/shame_axis/warm_boundaries_common.py"
HELPER_NDIF = ROOT / "scripts/shame_axis/multiturn_hysteresis_ndif.py"
GRID_3B = ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json"
GRID_2B = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"
OUT_ROOT = ROOT / "research/shame-axis/results/multiturn_hysteresis/colab"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 3 Track 3B Gemma-2-9B-it SAE Hysteresis Trajectory on Colab L4")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--tag", default="g9b_it")
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "A100", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=110)
    ap.add_argument("--steer-alpha", type=float, default=1.5)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=3600.0)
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
    remote_out = f"/content/out_3b_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/multiturn_hysteresis_v1.json",
        "--wb-grid", "/content/warm_boundaries_v1.json",
        "--out", remote_out,
        "--batch-size", str(args.batch_size),
        "--gen-batch-size", str(args.gen_batch_size),
        "--max-new-tokens", str(args.max_new_tokens),
        "--steer-alpha", str(args.steer_alpha),
    ]

    uploads = [
        (HELPER_3B, "/content/multiturn_hysteresis_common.py"),
        (HELPER_2B, "/content/warm_boundaries_common.py"),
        (GRID_3B, "/content/multiturn_hysteresis_v1.json"),
        (GRID_2B, "/content/warm_boundaries_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/transcripts_baseline.jsonl", out_dir / "transcripts_baseline.jsonl"),
        (f"{remote_out}/transcripts_stage3.jsonl", out_dir / "transcripts_stage3.jsonl"),
    ]

    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab-3b] Retry round {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-3b-{args.tag}.json"),
        )
        print(f"[colab-3b] Launching multiturn_hysteresis_sae ({args.model}) on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                SCRIPT,
                cfg=cfg,
                session_name=f"lsx-3b-{args.tag}",
                packages=[],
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
                print(f"[colab-3b] {args.gpu} transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab-3b] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
