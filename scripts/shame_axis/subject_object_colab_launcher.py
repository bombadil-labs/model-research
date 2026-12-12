"""Google Colab L4 launcher for Phase 5 Track 5A (`Gemma-2-9B-it` `bf16` + `131k` SAEs).

ALWAYS invoke through `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \
      python scripts/shame_axis/subject_object_colab_launcher.py --gpu L4

`lsx.core.colab.run_session_job` guarantees strict `try/finally` VM unassign -> 0 leaked VMs.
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

OUT_DIR = ROOT / "research/shame-axis/results/subject_object_operator/colab_9b"
DATASET = ROOT / "research/shame-axis/prompts/subject_object_4cues_v1.json"
MANIFEST = ROOT / "research/shame-axis/results/homology_and_audit/frozen_discovery_manifest.json"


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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100", "G4", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    check_cli_installed()
    assert DATASET.is_file(), f"Missing dataset: {DATASET}"
    assert MANIFEST.is_file(), f"Missing frozen manifest: {MANIFEST}"

    hf_token = resolve_hf_token()
    remote_env = {
        "HF_HUB_DISABLE_XET": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    script = ROOT / "scripts/shame_axis/subject_object_colab_9b.py"
    remote_out = "/content/out_p5a_9b"
    uploads = [
        (ROOT / "scripts/shame_axis/subject_object_common.py", "/content/subject_object_common.py"),
        (ROOT / "scripts/shame_axis/homology_and_audit_common.py", "/content/homology_and_audit_common.py"),
        (DATASET, "/content/subject_object_4cues_v1.json"),
        (MANIFEST, "/content/frozen_discovery_manifest.json"),
    ]
    downloads = [
        (f"{remote_out}/summary_colab9b.json", OUT_DIR / "summary_colab9b.json"),
        (f"{remote_out}/generations_colab9b_baseline.jsonl", OUT_DIR / "generations_colab9b_baseline.jsonl"),
        (f"{remote_out}/generations_colab9b_test3.jsonl", OUT_DIR / "generations_colab9b_test3.jsonl"),
    ]
    script_args = [
        "--dataset", "/content/subject_object_4cues_v1.json",
        "--manifest", "/content/frozen_discovery_manifest.json",
        "--out-dir", remote_out,
        "--batch-size", str(args.batch_size),
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[colab-5A] Pre-run usage:\n{usage()}", flush=True)
    res = None
    last_err: Exception | None = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab-5A] Retry {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path("/tmp/colab-lsx-5a-9b.json"),
        )
        print(f"[colab-5A] Launching on {args.gpu} -> {OUT_DIR}", flush=True)
        try:
            res = run_session_job(
                script,
                cfg=cfg,
                session_name="lsx-5a-9b",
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
                print(f"[colab-5A] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise

    print(f"[colab-5A] Post-run usage:\n{usage()}", flush=True)
    print(f"[colab-5A] Active sessions:\n{sessions()}", flush=True)
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
