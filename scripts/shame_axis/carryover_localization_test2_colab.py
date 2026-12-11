"""Colab L4 launcher for Phase 4 Track 4B Test 2 (Mid+Late vs Late-Only LoRA & Zero-Hook Multi-Turn Transfer).

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/carryover_localization_test2_colab.py --tag test2_g9b_it --gpu L4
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

SCRIPT = ROOT / "scripts/shame_axis/carryover_localization_test2.py"
UPLOADS = (
    (ROOT / "scripts/shame_axis/carryover_localization_common.py", "/content/carryover_localization_common.py"),
    (ROOT / "scripts/shame_axis/weight_space_lora.py", "/content/weight_space_lora.py"),
    (ROOT / "scripts/shame_axis/warm_boundaries_common.py", "/content/warm_boundaries_common.py"),
    (ROOT / "scripts/shame_axis/incoming_warmth_deconfound.py", "/content/incoming_warmth_deconfound.py"),
    (ROOT / "scripts/shame_axis/incoming_warmth_grader.py", "/content/incoming_warmth_grader.py"),
    (ROOT / "scripts/shame_axis/multiturn_hysteresis_common.py", "/content/multiturn_hysteresis_common.py"),
    (ROOT / "scripts/shame_axis/multiturn_hysteresis_sae.py", "/content/multiturn_hysteresis_sae.py"),
    (ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json", "/content/warm_boundaries_v1.json"),
    (ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json", "/content/multiturn_hysteresis_v1.json"),
    (ROOT / "research/narrative/prompts/absential_v2.json", "/content/absential_v2.json"),
    (ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json", "/content/incoming_warmth_deconfound_v1.json"),
)
OUT_ROOT = ROOT / "research/shame-axis/results/carryover_localization"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 4 Track 4B Test 2 on Colab L4")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--tag", default="test2_g9b_it")
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "A100", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=6600.0)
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
    remote_out = f"/content/out_4b_t2_{args.tag}"

    script_args = [
        "--model", args.model,
        "--wb-grid", "/content/warm_boundaries_v1.json",
        "--mt-grid", "/content/multiturn_hysteresis_v1.json",
        "--abs-grid", "/content/absential_v2.json",
        "--deconf-grid", "/content/incoming_warmth_deconfound_v1.json",
        "--out", remote_out,
    ]
    downloads = [
        (f"{remote_out}/test2_summary.json", out_dir / "test2_summary.json"),
        (f"{remote_out}/generations_test2_wb.jsonl", out_dir / "generations_test2_wb.jsonl"),
        (f"{remote_out}/generations_test2_deconfound.jsonl", out_dir / "generations_test2_deconfound.jsonl"),
        (f"{remote_out}/transcripts_test2_multiturn_transfer.jsonl", out_dir / "transcripts_test2_multiturn_transfer.jsonl"),
    ]

    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab-4b-t2] Retry {attempt+1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-4b-t2-{args.tag}.json"),
        )
        print(f"[colab-4b-t2] Launching Test 2 ({args.model}) on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                SCRIPT,
                cfg=cfg,
                session_name=f"lsx-4b-t2-{args.tag}",
                packages=[],
                uploads=list(UPLOADS),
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
                print(f"[colab-4b-t2] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab-4b-t2] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
