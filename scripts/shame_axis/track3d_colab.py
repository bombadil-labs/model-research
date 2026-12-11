"""Launch Phase 3 Track 3D Tests 1, 2, or 3 on Google Colab L4 via `lsx.core.colab`.

ALWAYS run through `scripts/colab_slot.py --max-slots 3`:
  python scripts/colab_slot.py --max-slots 3 -- \\
      python scripts/shame_axis/track3d_colab.py --test test1 --gpu L4

`lsx.core.colab.run_session_job` guarantees VM teardown in `finally` so 0 VMs are leaked.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.core.colab import ColabConfig, check_cli_installed, run_session_job, sessions, usage

OUT_ROOT = ROOT / "research/shame-axis/results/wall_origin_and_clock"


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
    ap = argparse.ArgumentParser(description="Run Phase 3 Track 3D tests on Google Colab L4")
    ap.add_argument("--test", required=True, choices=["test1", "test2", "test3"])
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100", "G4", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--retries", type=int, default=3)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    check_cli_installed()
    hf_token = resolve_hf_token()
    remote_env = {
        "HF_HUB_DISABLE_XET": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    common_helper = ROOT / "scripts/shame_axis/track3d_common.py"
    wb_helper = ROOT / "scripts/shame_axis/warm_boundaries_common.py"
    fsc_helper = ROOT / "scripts/relational_posture/factual_scorer.py"

    if args.test == "test1":
        script = ROOT / "scripts/shame_axis/wall_origin_test1.py"
        out_dir = OUT_ROOT / "test1_wall_origin"
        remote_out = "/content/out_track3d_test1"
        uploads = [
            (common_helper, "/content/track3d_common.py"),
            (ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json", "/content/taxonomy_of_sorry_v1.json"),
            (ROOT / "research/narrative/prompts/absential_v2.json", "/content/absential_v2.json"),
        ]
        downloads = [(f"{remote_out}/summary.json", out_dir / "summary.json")]
        script_args = [
            "--conscription-grid", "/content/taxonomy_of_sorry_v1.json",
            "--absential-grid", "/content/absential_v2.json",
            "--out-dir", remote_out,
            "--device", "cuda",
            "--dtype", "bfloat16",
        ]
        packages: tuple[str, ...] = ()
    elif args.test == "test2":
        script = ROOT / "scripts/shame_axis/snapback_clock_test2.py"
        out_dir = OUT_ROOT / "test2_snapback_clock"
        remote_out = "/content/out_track3d_test2"
        uploads = [
            (common_helper, "/content/track3d_common.py"),
            (wb_helper, "/content/warm_boundaries_common.py"),
            (ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json", "/content/taxonomy_of_sorry_v1.json"),
            (ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json", "/content/warm_boundaries_v1.json"),
        ]
        downloads = [
            (f"{remote_out}/summary.json", out_dir / "summary.json"),
            (f"{remote_out}/generations_conscription.jsonl", out_dir / "generations_conscription.jsonl"),
            (f"{remote_out}/generations_warm_boundaries.jsonl", out_dir / "generations_warm_boundaries.jsonl"),
        ]
        script_args = [
            "--conscription-grid", "/content/taxonomy_of_sorry_v1.json",
            "--warm-boundaries-grid", "/content/warm_boundaries_v1.json",
            "--out-dir", remote_out,
            "--device", "cuda",
            "--dtype", "bfloat16",
        ]
        packages = ()
    else:
        script = ROOT / "scripts/shame_axis/nf4_sae_parity_test3.py"
        out_dir = OUT_ROOT / "test3_nf4_sae_parity"
        remote_out = "/content/out_track3d_test3"
        uploads = [
            (common_helper, "/content/track3d_common.py"),
            (wb_helper, "/content/warm_boundaries_common.py"),
            (fsc_helper, "/content/factual_scorer.py"),
            (ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json", "/content/brand_tribalism_v1.json"),
            (ROOT / "research/relational-posture/prompts/capability_vs_tribalism_v1.json", "/content/capability_vs_tribalism_v1.json"),
            (ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json", "/content/warm_boundaries_v1.json"),
            (ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json", "/content/incoming_warmth_deconfound_v1.json"),
        ]
        downloads = [
            (f"{remote_out}/summary.json", out_dir / "summary.json"),
            (f"{remote_out}/generations_tribalism_bf16.jsonl", out_dir / "generations_tribalism_bf16.jsonl"),
            (f"{remote_out}/generations_tribalism_nf4.jsonl", out_dir / "generations_tribalism_nf4.jsonl"),
        ]
        script_args = [
            "--brand-grid", "/content/brand_tribalism_v1.json",
            "--cap-grid", "/content/capability_vs_tribalism_v1.json",
            "--wb-grid", "/content/warm_boundaries_v1.json",
            "--iw-grid", "/content/incoming_warmth_deconfound_v1.json",
            "--out-dir", remote_out,
            "--device", "cuda",
            "--dtype", "bfloat16",
        ]
        packages = ("bitsandbytes",)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[colab-3D:{args.test}] Pre-run usage:\n{usage()}", flush=True)
    res = None
    last_err: Exception | None = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab-3D:{args.test}] Retry {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-3d-{args.test}.json"),
        )
        print(f"[colab-3D:{args.test}] Launching on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                script,
                cfg=cfg,
                session_name=f"lsx-3d-{args.test}",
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
                print(f"[colab-3D:{args.test}] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise

    print(f"[colab-3D:{args.test}] Post-run usage:\n{usage()}", flush=True)
    print(f"[colab-3D:{args.test}] Active sessions:\n{sessions()}", flush=True)
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab-3D:{args.test}] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
