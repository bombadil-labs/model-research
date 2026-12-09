"""Launch `scripts/narrative/absential_v2.py` on a Google Colab GPU via `lsx.core.colab`.

Provisions a Colab VM (`--gpu auto` tries L4 -> A100 -> G4 -> H100 on HTTP 503),
uploads `absential_v2.py` and the frozen `absential_v2.json` grid, forwards `HF_TOKEN`
from the local environment (or `~/.bashrc`, never printed or committed), streams stdout
live, downloads `results.json`, `continuations.json`, and stage checkpoints into
`research/narrative/results/absential_v2/<tag>/`, and ALWAYS tears down the VM in
`lsx.core.colab.run_session_job`'s `finally` block.

Always wrap invocations in `flock /tmp/model-research-colab.lock` when running alongside
other research tracks:

  flock /tmp/model-research-colab.lock \\
    python scripts/narrative/absential_v2_colab.py \\
      --model google/gemma-2-9b-it --tag g9b_it --gpu L4 --layer-stride 4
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

SCRIPT = ROOT / "scripts/narrative/absential_v2.py"
GRID = ROOT / "research/narrative/prompts/absential_v2.json"
OUT_ROOT = ROOT / "research/narrative/results/absential_v2"


def resolve_hf_token() -> str:
    """Resolve HF token from env or interactive `~/.bashrc` without ever printing it."""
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


def build_script_args(args: argparse.Namespace, remote_out: str) -> list[str]:
    script_args = [
        "--model", args.model,
        "--grid", "/content/absential_v2.json",
        "--out-dir", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
        "--quantization", args.quantization,
        "--mode", args.mode,
        "--layer-stride", str(args.layer_stride),
        "--max-new-tokens", str(args.max_new_tokens),
    ]
    if args.skip_generation:
        script_args.append("--skip-generation")
    return script_args


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Absential v2 battery on Google Colab GPU")
    ap.add_argument("--model", required=True, help="HuggingFace repo id (e.g. google/gemma-2-9b-it)")
    ap.add_argument("--tag", required=True, help="Output subdir tag under results/absential_v2/<tag>")
    ap.add_argument("--gpu", default="auto", choices=["auto", "auto40", "auto80", "T4", "L4", "G4", "A100", "H100"])
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--quantization", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--mode", default="auto", choices=["auto", "base", "instruct"])
    ap.add_argument("--layer-stride", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=60)
    ap.add_argument("--skip-generation", action="store_true")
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
    remote_out = f"/content/out_{args.tag}"
    script_args = build_script_args(args, remote_out)

    downloads = [
        (f"{remote_out}/results.json", out_dir / "results.json"),
        (f"{remote_out}/stage1_checkpoint.json", out_dir / "stage1_checkpoint.json"),
        (f"{remote_out}/stage2_checkpoint.json", out_dir / "stage2_checkpoint.json"),
    ]
    if not args.skip_generation:
        downloads.append((f"{remote_out}/continuations.json", out_dir / "continuations.json"))

    if args.gpu == "auto":
        gpu_order = ["L4", "A100", "G4", "H100"]
    elif args.gpu == "auto40":
        gpu_order = ["A100", "G4", "H100"]
    elif args.gpu == "auto80":
        gpu_order = ["G4", "H100"]
    else:
        gpu_order = [args.gpu]
    last_err: Exception | None = None
    res = None
    for gpu_choice in gpu_order:
        cfg = ColabConfig(
            gpu=gpu_choice,
            high_mem=args.high_mem,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-absential-{args.tag}.json"),
        )
        print(
            f"[colab] Launching {args.model} (tag={args.tag}, stride={args.layer_stride}) "
            f"on {gpu_choice} -> {out_dir}",
            flush=True,
        )
        try:
            packages = ("bitsandbytes",) if args.quantization != "none" else ()
            res = run_session_job(
                SCRIPT,
                cfg=cfg,
                session_name=f"lsx-abs2-{args.tag}",
                packages=packages,
                uploads=[(GRID, "/content/absential_v2.json")],
                downloads=downloads,
                remote_env=remote_env,
                script_args=script_args,
                stream_output=True,
            )
            break
        except Exception as e:
            last_err = e
            if "HTTP 503" in str(e) and len(gpu_order) > 1:
                print(f"[colab] {gpu_choice} returned 503 capacity error; trying next GPU...", flush=True)
                continue
            raise

    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    print(f"[colab] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
