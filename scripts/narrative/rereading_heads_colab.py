"""Launch `scripts/narrative/rereading_heads.py` (Phase 2 Track 1B) on Google Colab GPU.

ALWAYS run under `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
    python scripts/narrative/rereading_heads_colab.py \\
      --model google/gemma-2-9b-it --tag g9b_it \\
      --domains absential,conscription --run-law-l9 --gpu L4
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job, sessions, usage

SCRIPT = ROOT / "scripts/narrative/rereading_heads.py"
ABS_GRID = ROOT / "research/narrative/prompts/absential_v2.json"
CON_GRID = ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json"
TRIB_GRID = ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json"
HOL_GRID = ROOT / "research/narrative/prompts/holonic_v2_rotated.json"
OUT_ROOT = ROOT / "research/narrative/results/rereading_heads"


def resolve_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or ""
    if token.strip():
        return token.strip()
    try:
        proc = subprocess.run(
            ["bash", "-ic", 'printf "%s" "${HF_TOKEN:-${HUGGINGFACE_API_KEY:-}}"'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Phase 2 Track 1B on Google Colab GPU")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--domains", default="absential,conscription")
    ap.add_argument("--run-law-l9", action="store_true")
    ap.add_argument("--compact-test2", action="store_true")
    ap.add_argument("--steer-alpha", type=float, default=2.0)
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100", "G4", "H100", "auto"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--timeout", type=float, default=5400.0)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    check_cli_installed()

    hf_token = resolve_hf_token()
    remote_env = {"HF_HUB_DISABLE_XET": "1"}
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_out = f"/content/out_track1b_{args.tag}"

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    uploads = [
        (ABS_GRID, "/content/absential_v2.json"),
        (CON_GRID, "/content/taxonomy_of_sorry_v1.json"),
        (TRIB_GRID, "/content/brand_tribalism_v1.json"),
    ]
    if args.run_law_l9:
        uploads.append((HOL_GRID, "/content/holonic_v2_rotated.json"))

    downloads = [(f"{remote_out}/summary.json", out_dir / "summary.json")]
    for dom in domains:
        downloads.append((f"{remote_out}/generations_{dom}.jsonl", out_dir / f"generations_{dom}.jsonl"))

    script_args = [
        "--model", args.model,
        "--domains", args.domains,
        "--steer-alpha", str(args.steer_alpha),
        "--max-new-tokens", str(args.max_new_tokens),
        "--batch-size", str(args.batch_size),
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--absential-grid", "/content/absential_v2.json",
        "--conscription-grid", "/content/taxonomy_of_sorry_v1.json",
        "--tribalism-grid", "/content/brand_tribalism_v1.json",
        "--holonic-grid", "/content/holonic_v2_rotated.json",
        "--out-dir", remote_out,
    ]
    if args.run_law_l9:
        script_args.append("--run-law-l9")
    if args.compact_test2:
        script_args.append("--compact-test2")

    gpu_order = ["L4", "A100", "G4"] if args.gpu == "auto" else [args.gpu]
    packages = ("bitsandbytes",) if args.quantization != "none" else ()

    print(f"[colab-1B] Pre-run usage:\n{usage()}", flush=True)
    res = None
    last_err: Exception | None = None
    for gpu_choice in gpu_order:
        cfg = ColabConfig(
            gpu=gpu_choice,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-1b-{args.tag}.json"),
        )
        print(
            f"[colab-1B] Launching {args.model} (tag={args.tag}, domains={args.domains}, l9={args.run_law_l9}) "
            f"on {gpu_choice} -> {out_dir}",
            flush=True,
        )
        try:
            res = run_session_job(
                SCRIPT,
                cfg=cfg,
                session_name=f"lsx-1b-{args.tag}",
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
            if "HTTP 503" in str(e) and len(gpu_order) > 1:
                print(f"[colab-1B] {gpu_choice} returned 503; trying next GPU...", flush=True)
                continue
            raise

    print(f"[colab-1B] Post-run usage:\n{usage()}", flush=True)
    print(f"[colab-1B] Active sessions:\n{sessions()}", flush=True)
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    print(f"[colab-1B] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
