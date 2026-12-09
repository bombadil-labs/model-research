"""Launch Leg 3 (RG Flow Revisited at Scale: 9B & 27B) on Google Colab GPU.

Uploads `rg_scale_revisit.py` and all 7 frozen prompt/corpus JSONs, runs on Colab L4/A100
with `AutoConfig` eager attention (`nf4` bf16 for 27B), downloads `summary.json`,
`depth_flow.json`, `sae_flow.json` (and `causal_ablation.json` on 9B), and ALWAYS tears down
the VM (`0` leaked VMs).

Usage:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/narrative/rg_scale_revisit_colab.py --preset 9b --gpu L4 --high-mem

  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/narrative/rg_scale_revisit_colab.py --preset 27b --gpu L4 --high-mem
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

SCRIPT = ROOT / "scripts/narrative/rg_scale_revisit.py"
OUT_ROOT = ROOT / "research/narrative/results/rg_scale_revisit"

DATA_FILES: tuple[tuple[pathlib.Path, str], ...] = (
    (ROOT / "research/narrative/results/broad_corpus.json", "/content/broad_corpus.json"),
    (ROOT / "research/narrative/prompts/picard.json", "/content/picard.json"),
    (ROOT / "research/narrative/prompts/narrative_theme_v1.json", "/content/narrative_theme_v1.json"),
    (ROOT / "research/narrative/prompts/narrative_mood_v1.json", "/content/narrative_mood_v1.json"),
    (ROOT / "research/narrative/prompts/narrative_factors_v1.json", "/content/narrative_factors_v1.json"),
    (ROOT / "research/narrative/prompts/absential_v2.json", "/content/absential_v2.json"),
    (ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json", "/content/taxonomy_of_sorry_v1.json"),
)

PRESETS: dict[str, dict] = {
    "9b": {
        "model": "google/gemma-2-9b-it",
        "tag": "g9b_it",
        "load_in_4bit": False,
        "run_causal": True,
        "packages": (),
        "saes": (
            "l20_16k:20:google/gemma-scope-9b-it-res:layer_20/width_16k/average_l0_47/params.npz",
            "l20_131k:20:google/gemma-scope-9b-it-res:layer_20/width_131k/average_l0_43/params.npz",
            "l31_16k:31:google/gemma-scope-9b-it-res:layer_31/width_16k/average_l0_43/params.npz",
            "l31_131k:31:google/gemma-scope-9b-it-res:layer_31/width_131k/average_l0_37/params.npz",
        ),
        "width_pairs": (
            "l20_131k:l20_16k",
            "l31_131k:l31_16k",
        ),
    },
    "27b": {
        "model": "google/gemma-2-27b-it",
        "tag": "g27b_it_nf4",
        "load_in_4bit": True,
        "run_causal": False,
        "packages": ("bitsandbytes",),
        "saes": (
            "l22_131k:22:google/gemma-scope-27b-pt-res:layer_22/width_131k/average_l0_48/params.npz",
            "l34_131k:34:google/gemma-scope-27b-pt-res:layer_34/width_131k/average_l0_38/params.npz",
        ),
        "width_pairs": (),
    },
}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Launch Leg 3 RG Scale Revisit on Colab GPU")
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS.keys()))
    ap.add_argument("--gpu", default="auto", choices=["auto", "L4", "A100", "G4", "H100"])
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--skip-depth", action="store_true")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args(argv)

    check_cli_installed()
    p = PRESETS[args.preset]
    tag = p["tag"]

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_API_KEY") or "").strip()
    if not hf_token:
        tok_path = pathlib.Path.home() / ".cache" / "huggingface" / "token"
        if tok_path.is_file():
            hf_token = tok_path.read_text(encoding="utf-8").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN / HUGGINGFACE_API_KEY not found before Colab VM allocation.")
    remote_env = {"HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1", "HF_TOKEN": hf_token}

    out_dir = OUT_ROOT / tag
    remote_out = f"/content/out_rg_{tag}"
    script_args: list[str] = [
        "--model", p["model"],
        "--data-dir", "/content",
        "--out", remote_out,
        "--device", "cuda",
        "--dtype", args.dtype,
    ]
    if p["load_in_4bit"]:
        script_args.append("--load-in-4bit")
    for s in p["saes"]:
        script_args.extend(["--sae", s])
    for wp in p["width_pairs"]:
        script_args.extend(["--width-pair", wp])
    if p["run_causal"]:
        script_args.append("--run-causal")
    if args.skip_depth:
        script_args.append("--skip-depth")

    downloads: list[tuple[str, pathlib.Path]] = [
        (f"{remote_out}/summary.json", out_dir / "summary.json"),
        (f"{remote_out}/sae_flow.json", out_dir / "sae_flow.json"),
    ]
    if not args.skip_depth:
        downloads.append((f"{remote_out}/depth_flow.json", out_dir / "depth_flow.json"))
    if p["run_causal"]:
        downloads.append((f"{remote_out}/causal_ablation.json", out_dir / "causal_ablation.json"))

    gpu_order = ["L4", "A100"] if args.gpu == "auto" else [args.gpu]
    last_err: Exception | None = None
    res = None

    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab] Retry {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        for gpu_choice in gpu_order:
            cfg = ColabConfig(
                gpu=gpu_choice,
                high_mem=args.high_mem,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-rg-{tag}.json"),
            )
            print(f"[colab] Launching {p['model']} ({tag}) on {gpu_choice} -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    SCRIPT,
                    cfg=cfg,
                    session_name=f"lsx-rg-{tag}",
                    packages=p["packages"],
                    uploads=DATA_FILES,
                    downloads=downloads,
                    remote_env=remote_env,
                    script_args=script_args,
                    stream_output=True,
                )
                break
            except Exception as e:
                last_err = e
                if "503" in str(e):
                    print(f"[colab] {gpu_choice} returned transient 503; trying next GPU...", flush=True)
                    continue
                raise
        if res is not None:
            break

    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab] Downloaded: {[str(x) for x in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
