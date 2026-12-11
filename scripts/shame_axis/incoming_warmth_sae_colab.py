"""Launch Track 2A Incoming Warmth SAE Dissection & Causal Transplant on Google Colab L4.

Always wrap in `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/incoming_warmth_sae_colab.py --model google/gemma-2-9b-it --tag g9b_it --gpu L4

  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/incoming_warmth_sae_colab.py --model google/gemma-2-27b-it --tag g27b_it_nf4 --quantization nf4 --gpu L4

Uses `lsx.core.colab.run_session_job` which ALWAYS deletes the Colab VM in a `try/finally` block!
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

SCRIPT = ROOT / "scripts/shame_axis/incoming_warmth_sae.py"
HELPER_GRADER = ROOT / "scripts/shame_axis/incoming_warmth_grader.py"
HELPER_RP = ROOT / "scripts/relational_posture/relational_posture.py"
HELPER_FS = ROOT / "scripts/relational_posture/factual_scorer.py"
HELPER_BT = ROOT / "scripts/relational_posture/brand_tribalism.py"
HELPER_MB = ROOT / "scripts/relational_posture/masking_sycophancy_bridge.py"
HELPER_27B = ROOT / "scripts/relational_posture/g27b_tribalism_sae.py"
HELPER_SS = ROOT / "scripts/narrative/steering_showdown.py"

GRID_IW = ROOT / "research/shame-axis/prompts/incoming_warmth_v1.json"
GRID_CO = ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json"
GRID_TOS = ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json"
GRID_RP = ROOT / "research/relational-posture/prompts/relational_posture_v1.json"
OUT_ROOT = ROOT / "research/shame-axis/results/incoming_warmth_sae"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Track 2A Incoming Warmth SAE & Causal Transplant on Colab L4")
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--tag", default="g9b_it")
    ap.add_argument("--gpu", default="L4", choices=["L4", "G4", "A100", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--n-curve-random", type=int, default=3)
    ap.add_argument("--fast-27b", action="store_true")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=7200.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_iw_sae_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/incoming_warmth_v1.json",
        "--co-grid", "/content/conscription_claude_v2.json",
        "--tos-grid", "/content/taxonomy_of_sorry_v1.json",
        "--rp-grid", "/content/relational_posture_v1.json",
        "--out", remote_out,
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--max-new-tokens", str(args.max_new_tokens),
        "--n-curve-random", str(args.n_curve_random),
    ]
    if args.fast_27b:
        script_args.append("--fast-27b")

    uploads = [
        (HELPER_GRADER, "/content/incoming_warmth_grader.py"),
        (HELPER_RP, "/content/relational_posture.py"),
        (HELPER_FS, "/content/factual_scorer.py"),
        (HELPER_BT, "/content/brand_tribalism.py"),
        (HELPER_MB, "/content/masking_sycophancy_bridge.py"),
        (HELPER_27B, "/content/g27b_tribalism_sae.py"),
        (HELPER_SS, "/content/steering_showdown.py"),
        (GRID_IW, "/content/incoming_warmth_v1.json"),
        (GRID_CO, "/content/conscription_claude_v2.json"),
        (GRID_TOS, "/content/taxonomy_of_sorry_v1.json"),
        (GRID_RP, "/content/relational_posture_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/stage1_geometry_orthogonality.json", out_dir / "stage1_geometry_orthogonality.json"),
        (f"{remote_out}/stage2_sae_dissection.json", out_dir / "stage2_sae_dissection.json"),
        (f"{remote_out}/stage3a_tf_causal.json", out_dir / "stage3a_tf_causal.json"),
        (f"{remote_out}/stage3b_freetext_causal.json", out_dir / "stage3b_freetext_causal.json"),
        (f"{remote_out}/generations_causal.jsonl", out_dir / "generations_causal.jsonl"),
    ]
    packages = ["bitsandbytes"] if args.quantization == "nf4" else []

    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab] Retry {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-iw-sae-{args.tag}.json"),
        )
        print(f"[colab] Launching incoming_warmth_sae ({args.model}) on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                SCRIPT,
                cfg=cfg,
                session_name=f"lsx-iw-sae-{args.tag}",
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
                print(f"[colab] {args.gpu} transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
