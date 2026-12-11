"""Launch `scripts/shame_axis/weight_space_lora.py` on Google Colab L4 via `lsx.core.colab`.

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/weight_space_lora_colab.py --tag g9b_it --gpu L4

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

SCRIPT = ROOT / "scripts/shame_axis/weight_space_lora.py"
HELPERS = (
    (ROOT / "scripts/shame_axis/warm_boundaries_common.py", "/content/warm_boundaries_common.py"),
    (ROOT / "scripts/shame_axis/incoming_warmth_deconfound.py", "/content/incoming_warmth_deconfound.py"),
    (ROOT / "scripts/shame_axis/incoming_warmth_grader.py", "/content/incoming_warmth_grader.py"),
)
GRIDS = (
    (ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json", "/content/warm_boundaries_v1.json"),
    (ROOT / "research/narrative/prompts/absential_v2.json", "/content/absential_v2.json"),
    (ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json", "/content/incoming_warmth_deconfound_v1.json"),
)
OUT_ROOT = ROOT / "research/shame-axis/results/weight_space_lora"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 3 Track 3A Weight-Space LoRA on Colab L4")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--tag", default="g9b_it")
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "A100", "H100", "auto"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--on-policy-neg-weight", type=float, default=0.0)
    ap.add_argument("--lambda-sft", type=float, default=0.25)
    ap.add_argument("--lambda-re", type=float, default=1.0)
    ap.add_argument("--lambda-rep", type=float, default=0.25)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--test3-max-new-tokens", type=int, default=160)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--arms", default="late_mlp_lora,late_mlp_lora_no_rep,late_attn_lora,late_full_lora,shuffled_control_lora,random_weight_lora")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--retries", type=int, default=3)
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
    remote_out = f"/content/out_t3a_{args.tag}"

    script_args = [
        "--model", args.model,
        "--wb-grid", "/content/warm_boundaries_v1.json",
        "--abs-grid", "/content/absential_v2.json",
        "--deconf-grid", "/content/incoming_warmth_deconfound_v1.json",
        "--out", remote_out,
        "--dtype", args.dtype,
        "--lr", str(args.lr),
        "--epochs", str(args.epochs),
        "--grad-accum", str(args.grad_accum),
        "--warmup-steps", str(args.warmup_steps),
        "--beta", str(args.beta),
        "--gamma", str(args.gamma),
        "--on-policy-neg-weight", str(args.on_policy_neg_weight),
        "--lambda-sft", str(args.lambda_sft),
        "--lambda-re", str(args.lambda_re),
        "--lambda-rep", str(args.lambda_rep),
        "--dropout", str(args.dropout),
        "--batch-size", str(args.batch_size),
        "--gen-batch-size", str(args.gen_batch_size),
        "--max-new-tokens", str(args.max_new_tokens),
        "--test3-max-new-tokens", str(args.test3_max_new_tokens),
        "--arms", args.arms,
        "--seed", str(args.seed),
    ]
    if args.preflight_only:
        script_args.append("--preflight-only")

    uploads = [*HELPERS, *GRIDS]
    if args.preflight_only:
        downloads = [
            (f"{remote_out}/preflight.json", out_dir / "preflight.json"),
        ]
    else:
        downloads = [
            (f"{remote_out}/summary.json", out_dir / "summary.json"),
            (f"{remote_out}/generations_lora.jsonl", out_dir / "generations_lora.jsonl"),
            (f"{remote_out}/generations_test3_deconfound.jsonl", out_dir / "generations_test3_deconfound.jsonl"),
        ]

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
                config_path=pathlib.Path(f"/tmp/colab-lsx-t3a-{args.tag}.json"),
            )
            print(f"[colab] Launching weight_space_lora ({args.model}, preflight={args.preflight_only}) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-t3a-{args.tag}",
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
