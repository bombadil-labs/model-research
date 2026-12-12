"""Launch `scripts/shame_axis/track6c_train_eval.py` on Google Colab A100-80GB / H100-80GB
via `lsx.core.colab.run_session_job` (guaranteed `try/finally` VM teardown).

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/track6c_colab.py \\
          --model google/gemma-2-9b-it --tag g9b_it --gpu A100 --high-mem --run-part1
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

SCRIPT = ROOT / "scripts/shame_axis/track6c_train_eval.py"
HELPERS = (
    (ROOT / "scripts/shame_axis/track6c_common.py", "/content/track6c_common.py"),
    (ROOT / "scripts/shame_axis/weight_space_lora.py", "/content/weight_space_lora.py"),
    (ROOT / "scripts/shame_axis/warm_boundaries_common.py", "/content/warm_boundaries_common.py"),
    (ROOT / "scripts/shame_axis/incoming_warmth_deconfound.py", "/content/incoming_warmth_deconfound.py"),
    (ROOT / "scripts/shame_axis/incoming_warmth_grader.py", "/content/incoming_warmth_grader.py"),
    (ROOT / "scripts/shame_axis/multiturn_hysteresis_common.py", "/content/multiturn_hysteresis_common.py"),
    (ROOT / "scripts/shame_axis/multiturn_hysteresis_sae.py", "/content/multiturn_hysteresis_sae.py"),
)
GRIDS = (
    (ROOT / "research/shame-axis/prompts/track6c_acquisition_v1.json", "/content/track6c_acquisition_v1.json"),
    (ROOT / "research/shame-axis/prompts/track6c_acquisition_manifest.json", "/content/track6c_acquisition_manifest.json"),
    (ROOT / "research/shame-axis/prompts/narrative_ownership_2x2_v1.json", "/content/narrative_ownership_2x2_v1.json"),
    (ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json", "/content/multiturn_hysteresis_v1.json"),
    (ROOT / "research/narrative/prompts/absential_v2.json", "/content/absential_v2.json"),
)
OUT_ROOT = ROOT / "research/shame-axis/results/geometric_rotation_acquisition"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch Phase 6 Track 6C on Google Colab A100/H100")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="A100", choices=["L4", "A100", "H100", "auto", "auto_l4"])
    ap.add_argument("--high-mem", action="store_true", default=True)
    ap.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--curricula", default="C1_resistance_only_dpo,C2_joint_contrastive_dpo,C3_narrative_scaffold_curriculum,C4_geometric_rotation_dpo")
    ap.add_argument("--run-part1", action="store_true")
    ap.add_argument("--skip-part2", action="store_true")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--beta", type=float, default=2.5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lambda-sft", type=float, default=0.15)
    ap.add_argument("--lambda-geo", type=float, default=1.5)
    ap.add_argument("--lambda-norm", type=float, default=0.25)
    ap.add_argument("--target-cos", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--retries", type=int, default=45)
    ap.add_argument("--retry-wait-s", type=int, default=60)
    ap.add_argument("--timeout", type=float, default=7200.0)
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
    remote_out = f"/content/out_t6c_{args.tag}"

    script_args = [
        "--model", args.model,
        "--grid", "/content/track6c_acquisition_v1.json",
        "--manifest", "/content/track6c_acquisition_manifest.json",
        "--p5b-grid", "/content/narrative_ownership_2x2_v1.json",
        "--mt-grid", "/content/multiturn_hysteresis_v1.json",
        "--abs-grid", "/content/absential_v2.json",
        "--out", remote_out,
        "--seeds", args.seeds,
        "--curricula", args.curricula,
        "--lr", str(args.lr),
        "--epochs", str(args.epochs),
        "--grad-accum", str(args.grad_accum),
        "--beta", str(args.beta),
        "--gamma", str(args.gamma),
        "--lambda-sft", str(args.lambda_sft),
        "--lambda-geo", str(args.lambda_geo),
        "--lambda-norm", str(args.lambda_norm),
        "--target-cos", str(args.target_cos),
        "--batch-size", str(args.batch_size),
        "--gen-batch-size", str(args.gen_batch_size),
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    if args.run_part1:
        script_args.append("--run-part1")
    if args.skip_part2:
        script_args.append("--skip-part2")
    if args.skip_base:
        script_args.append("--skip-base")
    if args.skip_random:
        script_args.append("--skip-random")

    uploads = [*HELPERS, *GRIDS]
    downloads = [(f"{remote_out}/summary.json", out_dir / "summary.json")]
    if args.run_part1:
        downloads.append((f"{remote_out}/generations_part1.jsonl", out_dir / "generations_part1.jsonl"))
    if not args.skip_part2:
        downloads.append((f"{remote_out}/generations_part2.jsonl", out_dir / "generations_part2.jsonl"))

    if args.gpu == "auto":
        gpu_order: list[tuple[str, bool]] = [("A100", True), ("A100", False)]
    elif args.gpu == "auto_l4":
        gpu_order = [("A100", True), ("A100", False), ("L4", False)]
    else:
        gpu_order = [(args.gpu, args.high_mem)]
    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = min(int(args.retry_wait_s), 30 + 15 * attempt)
            print(f"[colab] Retry round {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        for gpu_choice, hm_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                high_mem=hm_choice,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-t6c-{args.tag}.json"),
            )
            print(
                f"[colab] Launching Track 6C ({args.model}, tag={args.tag}, seeds={args.seeds}) "
                f"on {gpu_choice} high_mem={hm_choice} -> {out_dir}",
                flush=True,
            )
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-t6c-{args.tag}",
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
                    print(f"[colab] {gpu_choice} (high_mem={hm_choice}) transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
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
