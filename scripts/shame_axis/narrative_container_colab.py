"""Launch Phase 5 Track 5B Colab L4 jobs (`job1` = 9B SAEs + Test 2B Causal; `job2` = Test 3 Base vs IT 2x2).

ALWAYS run via `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/narrative_container_colab.py --job job1 --gpu L4

`lsx.core.colab.run_session_job` guarantees strict `try/finally` VM unassign so 0 VMs are leaked.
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

OUT_ROOT = ROOT / "research/shame-axis/results/narrative_container_sculpted_subject/colab"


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
    ap = argparse.ArgumentParser(description="Run Phase 5 Track 5B jobs on Google Colab L4")
    ap.add_argument("--job", required=True, choices=["job1", "job2"])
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

    ncc_helper = ROOT / "scripts/shame_axis/narrative_container_common.py"
    t3d_helper = ROOT / "scripts/shame_axis/track3d_common.py"
    wb_helper = ROOT / "scripts/shame_axis/warm_boundaries_common.py"
    grid_file = ROOT / "research/shame-axis/prompts/narrative_ownership_2x2_v1.json"
    wb_file = ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json"

    if args.job == "job1":
        script = ROOT / "scripts/shame_axis/narrative_container_9b_sae_test2b.py"
        out_dir = OUT_ROOT / "job1_g9b_sae_test2b"
        remote_out = "/content/out_track5b_job1"
        uploads = [
            (ncc_helper, "/content/narrative_container_common.py"),
            (t3d_helper, "/content/track3d_common.py"),
            (wb_helper, "/content/warm_boundaries_common.py"),
            (grid_file, "/content/narrative_ownership_2x2_v1.json"),
            (wb_file, "/content/warm_boundaries_v1.json"),
        ]
        downloads = [
            (f"{remote_out}/summary.json", out_dir / "summary.json"),
            (f"{remote_out}/generations_test1_9b.jsonl", out_dir / "generations_test1_9b.jsonl"),
            (f"{remote_out}/generations_test2a_9b.jsonl", out_dir / "generations_test2a_9b.jsonl"),
            (f"{remote_out}/generations_test2b_causal.jsonl", out_dir / "generations_test2b_causal.jsonl"),
        ]
        script_args = [
            "--grid", "/content/narrative_ownership_2x2_v1.json",
            "--wb-grid", "/content/warm_boundaries_v1.json",
            "--out-dir", remote_out,
            "--device", "cuda",
            "--dtype", "bfloat16",
        ]
    else:
        script = ROOT / "scripts/shame_axis/narrative_container_test3_base_it.py"
        out_dir = OUT_ROOT / "job2_test3_base_vs_it"
        remote_out = "/content/out_track5b_job2"
        uploads = [
            (ncc_helper, "/content/narrative_container_common.py"),
            (t3d_helper, "/content/track3d_common.py"),
            (grid_file, "/content/narrative_ownership_2x2_v1.json"),
        ]
        downloads = [
            (f"{remote_out}/summary.json", out_dir / "summary.json"),
            (f"{remote_out}/generations_test3_base_it.jsonl", out_dir / "generations_test3_base_it.jsonl"),
        ]
        script_args = [
            "--grid", "/content/narrative_ownership_2x2_v1.json",
            "--out-dir", remote_out,
            "--device", "cuda",
            "--dtype", "bfloat16",
        ]

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[colab-5B:{args.job}] Pre-run usage:\n{usage()}", flush=True)
    res = None
    last_err: Exception | None = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab-5B:{args.job}] Retry {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-5b-{args.job}.json"),
        )
        print(f"[colab-5B:{args.job}] Launching on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                script,
                cfg=cfg,
                session_name=f"lsx-5b-{args.job}",
                packages=(),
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
                print(f"[colab-5B:{args.job}] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise

    print(f"[colab-5B:{args.job}] Post-run usage:\n{usage()}", flush=True)
    print(f"[colab-5B:{args.job}] Active sessions:\n{sessions()}", flush=True)
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab-5B:{args.job}] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
