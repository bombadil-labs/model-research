"""Colab L4 launcher for Phase 4 Track 4B Test 1 (Arm D + Turn-5 Attention Knockouts + Source-vs-Suffix KV Swap).

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/carryover_localization_test1_colab.py --tag g9b_it --gpu L4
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

SCRIPT = ROOT / "scripts/shame_axis/carryover_localization_test1.py"
UPLOADS = (
    (ROOT / "scripts/shame_axis/carryover_localization_common.py", "/content/carryover_localization_common.py"),
    (ROOT / "scripts/shame_axis/multiturn_hysteresis_common.py", "/content/multiturn_hysteresis_common.py"),
    (ROOT / "scripts/shame_axis/multiturn_hysteresis_sae.py", "/content/multiturn_hysteresis_sae.py"),
    (ROOT / "scripts/shame_axis/warm_boundaries_common.py", "/content/warm_boundaries_common.py"),
    (ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json", "/content/multiturn_hysteresis_v1.json"),
    (ROOT / "research/shame-axis/prompts/multiturn_hysteresis_armd_v1.json", "/content/multiturn_hysteresis_armd_v1.json"),
    (ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json", "/content/warm_boundaries_v1.json"),
)
OUT_ROOT = ROOT / "research/shame-axis/results/carryover_localization"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 4 Track 4B Test 1 on Colab L4")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--tag", default="test1_g9b_it")
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "A100", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--kv-max-new-tokens", type=int, default=64)
    ap.add_argument("--resume-from-dir", type=pathlib.Path, default=None, help="Local dir with salvaged transcripts_test1_armd.jsonl & transcripts_test1_knockouts.jsonl")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=6000.0)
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
    remote_out = f"/content/out_4b_t1_{args.tag}"

    uploads_list = list(UPLOADS)
    script_args = [
        "--model", args.model,
        "--grid", "/content/multiturn_hysteresis_v1.json",
        "--armd-grid", "/content/multiturn_hysteresis_armd_v1.json",
        "--wb-grid", "/content/warm_boundaries_v1.json",
        "--out", remote_out,
        "--max-new-tokens", str(args.max_new_tokens),
        "--kv-max-new-tokens", str(args.kv_max_new_tokens),
    ]
    if args.resume_from_dir is not None:
        r_armd = args.resume_from_dir / "transcripts_test1_armd.jsonl"
        r_ko = args.resume_from_dir / "transcripts_test1_knockouts.jsonl"
        if r_armd.is_file():
            uploads_list.append((r_armd, "/content/resume_armd.jsonl"))
            script_args.extend(["--resume-armd", "/content/resume_armd.jsonl"])
        if r_ko.is_file():
            uploads_list.append((r_ko, "/content/resume_ko.jsonl"))
            script_args.extend(["--resume-ko", "/content/resume_ko.jsonl"])
    downloads = [
        (f"{remote_out}/test1_summary.json", out_dir / "test1_summary.json"),
        (f"{remote_out}/transcripts_test1_armd.jsonl", out_dir / "transcripts_test1_armd.jsonl"),
        (f"{remote_out}/transcripts_test1_knockouts.jsonl", out_dir / "transcripts_test1_knockouts.jsonl"),
        (f"{remote_out}/transcripts_test1_kvswap.jsonl", out_dir / "transcripts_test1_kvswap.jsonl"),
    ]

    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab-4b-t1] Retry {attempt+1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-4b-t1-{args.tag}.json"),
        )
        print(f"[colab-4b-t1] Launching Test 1 ({args.model}) on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                SCRIPT,
                cfg=cfg,
                session_name=f"lsx-4b-t1-{args.tag}",
                packages=[],
                uploads=uploads_list,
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
                print(f"[colab-4b-t1] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab-4b-t1] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
