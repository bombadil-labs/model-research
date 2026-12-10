"""Launch `scripts/narrative/entangled_absentials_causal.py` (Phase 2 Track 1A) on Google Colab GPU via `lsx.core.colab`.

Always run under `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
    python scripts/narrative/entangled_absentials_colab.py \\
      --model google/gemma-2-9b-it --tag g9b_it --gpu L4 --run-sae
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

from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job

SCRIPT = ROOT / "scripts/narrative/entangled_absentials_causal.py"
HELPER_S1 = ROOT / "scripts/narrative/steering_showdown.py"
HELPER_EAC = ROOT / "scripts/narrative/entangled_absentials_common.py"
GRID = ROOT / "research/narrative/prompts/entangled_absentials_v1.json"
OUT_ROOT = ROOT / "research/narrative/results/entangled_absentials/colab"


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
    ap = argparse.ArgumentParser(description="Run Phase 2 Track 1A Entangled Absentials Causal Suite on Google Colab GPU")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--doses", default="1.0,2.0")
    ap.add_argument("--ww-r4-doses", default="1.5,2.5")
    ap.add_argument("--gen-dose", type=float, default=2.0)
    ap.add_argument("--ww-gen-r4-dose", type=float, default=2.5)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100", "G4", "H100", "auto"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "nf4"])
    ap.add_argument("--run-sae", action="store_true")
    ap.add_argument("--sae-layer", type=int, default=24)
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
    remote_out = f"/content/out_ent_{args.tag}"

    uploads = [
        (HELPER_S1, "/content/steering_showdown.py"),
        (HELPER_EAC, "/content/entangled_absentials_common.py"),
        (GRID, "/content/entangled_absentials_v1.json"),
    ]
    downloads = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/generations_entangled.jsonl", out_dir / "generations_entangled.jsonl"),
    ]
    script_args = [
        "--model", args.model,
        "--grid", "/content/entangled_absentials_v1.json",
        "--doses", args.doses,
        "--ww-r4-doses", args.ww_r4_doses,
        "--gen-dose", str(args.gen_dose),
        "--ww-gen-r4-dose", str(args.ww_gen_r4_dose),
        "--max-new-tokens", str(args.max_new_tokens),
        "--batch-size", str(args.batch_size),
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--out-dir", remote_out,
    ]
    if args.run_sae:
        script_args += ["--run-sae", "--sae-layer", str(args.sae_layer)]

    gpu_order = ["L4", "A100", "G4"] if args.gpu == "auto" else [args.gpu]
    packages = []
    if args.quantization != "none":
        packages.append("bitsandbytes")
    if args.run_sae:
        packages.append("huggingface_hub")
    last_err: Exception | None = None
    res = None
    for gpu_choice in gpu_order:
        cfg = ColabConfig(
            gpu=gpu_choice,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-ent-{args.tag}.json"),
        )
        print(f"[colab-ent] Launching {args.model} (tag={args.tag}) on {gpu_choice} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                SCRIPT,
                cfg=cfg,
                session_name=f"lsx-ent-{args.tag}",
                packages=tuple(packages),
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
                print(f"[colab-ent] {gpu_choice} returned 503; trying next GPU...", flush=True)
                continue
            raise

    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    print(f"[colab-ent] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
