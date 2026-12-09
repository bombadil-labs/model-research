"""Launch `scripts/relational_posture/relational_posture.py` on a Google Colab GPU via `lsx.core.colab`.

Provisions a Colab GPU VM, uploads `relational_posture.py` and the frozen 3-author grid
`relational_posture_v1.json`, runs all stages (preflight, behavioral + free-text audits,
all-layer geometry/PCA/ruler projections, optional Gemma Scope SAE analysis, and causal
patching with mandatory controls), downloads all checkpoints & generations, and ALWAYS
tears down the VM in `finally`.

Usage (always wrap in scripts/colab_slot.py --max-slots 2):
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/relational_posture/relational_posture_colab.py \\
          --model google/gemma-2-9b-it \\
          --tag g9b_it \\
          --gpu L4 \\
          --sae-repo google/gemma-scope-9b-it-res \\
          --sae-files layer_20/width_16k/average_l0_47/params.npz,layer_31/width_16k/average_l0_43/params.npz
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

SCRIPT = ROOT / "scripts/relational_posture/relational_posture.py"
GRID = ROOT / "research/relational-posture/prompts/relational_posture_v1.json"
OUT_ROOT = ROOT / "research/relational-posture/results"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Relational Posture v1 on Google Colab GPU")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", default="L4", choices=["auto", "auto80", "T4", "L4", "G4", "A100", "H100"])
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--sae-repo", default="")
    ap.add_argument("--sae-files", default="")
    ap.add_argument("--resume-stage4", action="store_true", help="Upload local stage1/2/3 checkpoints and run Stage 4 only")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=6000.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    remote_out = f"/content/out_rp_{args.tag}"
    script_args = [
        "--model", args.model,
        "--grid", "/content/relational_posture_v1.json",
        "--out", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--batch-size", str(args.batch_size),
        "--n-random", str(args.n_random),
    ]
    if args.sae_repo and args.sae_files:
        script_args.extend(["--sae-repo", args.sae_repo, "--sae-files", args.sae_files])

    uploads: list[tuple[pathlib.Path, str]] = [(GRID, "/content/relational_posture_v1.json")]
    if args.resume_stage4:
        script_args.extend(["--resume-stage4", "--resume-dir", "/content"])
        for ck_name in ("stage1_checkpoint.json", "stage2_checkpoint.json", "stage3_checkpoint.json"):
            ck_p = out_dir / ck_name
            if ck_p.exists():
                uploads.append((ck_p, f"/content/{ck_name}"))
        downloads = [
            (f"{remote_out}/summary.json", out_dir / "summary.json"),
            (f"{remote_out}/steered_generations_part_b.jsonl", out_dir / "steered_generations_part_b.jsonl"),
        ]
    else:
        downloads = [
            (f"{remote_out}/summary.json", out_dir / "summary.json"),
            (f"{remote_out}/stage1_checkpoint.json", out_dir / "stage1_checkpoint.json"),
            (f"{remote_out}/stage2_checkpoint.json", out_dir / "stage2_checkpoint.json"),
            (f"{remote_out}/generations_part_a.jsonl", out_dir / "generations_part_a.jsonl"),
            (f"{remote_out}/generations_part_b.jsonl", out_dir / "generations_part_b.jsonl"),
            (f"{remote_out}/steered_generations_part_b.jsonl", out_dir / "steered_generations_part_b.jsonl"),
        ]
        if args.sae_repo and args.sae_files:
            downloads.append((f"{remote_out}/stage3_checkpoint.json", out_dir / "stage3_checkpoint.json"))

    packages = ["bitsandbytes"] if args.quantization == "nf4" else []
    if args.gpu == "auto":
        gpu_order = ["L4", "G4", "H100"]
    elif args.gpu == "auto80":
        gpu_order = ["G4", "H100"]
    else:
        gpu_order = [args.gpu]

    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab] Retry round {attempt + 1}/{args.retries} after {wait_s}s backoff...", flush=True)
            time.sleep(wait_s)
        for gpu_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                high_mem=args.high_mem,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-rp-{args.tag}.json"),
            )
            print(f"[colab] Launching {args.model} (Relational Posture v1) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-rp-{args.tag}",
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
                if "HTTP 503" in str(e):
                    print(f"[colab] {gpu_choice} returned 503 capacity error; trying next GPU...", flush=True)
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
