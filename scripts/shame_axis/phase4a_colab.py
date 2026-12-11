"""Unified Google Colab L4 launcher for Phase 4 Track 4A (`--mode freeze | eval9b | eval27b`).

ALWAYS invoke through `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/phase4a_colab.py --mode freeze --gpu L4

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

RES_ROOT = ROOT / "research/shame-axis/results/homology_and_audit"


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
    ap.add_argument("--mode", required=True, choices=["freeze", "patch9b_freeze", "eval9b", "eval27b"])
    ap.add_argument("--gpu", default="L4", choices=["L4", "A100", "G4", "H100"])
    ap.add_argument("--auth", default="adc", choices=["adc", "oauth2"])
    ap.add_argument("--timeout", type=float, default=5400.0)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--expected-manifest-sha", default=None)
    args = ap.parse_args(argv)

    check_cli_installed()
    hf_token = resolve_hf_token()
    remote_env = {
        "HF_HUB_DISABLE_XET": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if hf_token:
        remote_env["HF_TOKEN"] = hf_token

    common_hac = ROOT / "scripts/shame_axis/homology_and_audit_common.py"
    common_t3d = ROOT / "scripts/shame_axis/track3d_common.py"
    common_wbc = ROOT / "scripts/shame_axis/warm_boundaries_common.py"

    if args.mode == "freeze":
        script = ROOT / "scripts/shame_axis/freeze_discovery_colab.py"
        out_dir = RES_ROOT / "discovery_freeze"
        remote_out = "/content/out_p4a_freeze"
        # ZERO OOD files uploaded in freeze mode!
        uploads = [
            (common_hac, "/content/homology_and_audit_common.py"),
            (common_t3d, "/content/track3d_common.py"),
            (common_wbc, "/content/warm_boundaries_common.py"),
            (ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json", "/content/warm_boundaries_v1.json"),
            (ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json", "/content/incoming_warmth_deconfound_v1.json"),
            (ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json", "/content/conscription_claude_v2.json"),
            (ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json", "/content/brand_tribalism_v1.json"),
            (ROOT / "research/narrative/prompts/two_absential_v1.json", "/content/two_absential_v1.json"),
        ]
        downloads = [(f"{remote_out}/discovery_freeze_colab.json", out_dir / "discovery_freeze_colab.json")]
        script_args = [
            "--wb-grid", "/content/warm_boundaries_v1.json",
            "--iw-grid", "/content/incoming_warmth_deconfound_v1.json",
            "--cc-grid", "/content/conscription_claude_v2.json",
            "--bt-grid", "/content/brand_tribalism_v1.json",
            "--ta-grid", "/content/two_absential_v1.json",
            "--out-dir", remote_out,
        ]
        packages: tuple[str, ...] = ("bitsandbytes",)
    elif args.mode == "patch9b_freeze":
        script = ROOT / "scripts/shame_axis/freeze_discovery_colab.py"
        out_dir = RES_ROOT / "discovery_freeze"
        remote_out = "/content/out_p4a_freeze"
        existing_f = out_dir / "discovery_freeze_colab.json"
        assert existing_f.exists()
        uploads = [
            (common_hac, "/content/homology_and_audit_common.py"),
            (common_t3d, "/content/track3d_common.py"),
            (common_wbc, "/content/warm_boundaries_common.py"),
            (existing_f, "/content/existing_freeze.json"),
            (ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json", "/content/warm_boundaries_v1.json"),
            (ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json", "/content/incoming_warmth_deconfound_v1.json"),
            (ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json", "/content/conscription_claude_v2.json"),
            (ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json", "/content/brand_tribalism_v1.json"),
            (ROOT / "research/narrative/prompts/two_absential_v1.json", "/content/two_absential_v1.json"),
        ]
        downloads = [(f"{remote_out}/discovery_freeze_colab.json", out_dir / "discovery_freeze_colab.json")]
        script_args = [
            "--wb-grid", "/content/warm_boundaries_v1.json",
            "--iw-grid", "/content/incoming_warmth_deconfound_v1.json",
            "--cc-grid", "/content/conscription_claude_v2.json",
            "--bt-grid", "/content/brand_tribalism_v1.json",
            "--ta-grid", "/content/two_absential_v1.json",
            "--out-dir", remote_out,
            "--patch-9b-sae-only", "/content/existing_freeze.json",
        ]
        packages = ()
    elif args.mode == "eval9b":
        script = ROOT / "scripts/shame_axis/eval_ood_colab_9b.py"
        out_dir = RES_ROOT / "colab_9b"
        remote_out = "/content/out_p4a_eval9b"
        manifest = RES_ROOT / "frozen_discovery_manifest.json"
        assert manifest.exists(), f"Frozen manifest missing: {manifest}"
        uploads = [
            (common_hac, "/content/homology_and_audit_common.py"),
            (common_t3d, "/content/track3d_common.py"),
            (common_wbc, "/content/warm_boundaries_common.py"),
            (manifest, "/content/frozen_discovery_manifest.json"),
            (ROOT / "research/shame-axis/prompts/ood_neuroanatomy_108_v1.json", "/content/ood_neuroanatomy_108_v1.json"),
            (ROOT / "research/shame-axis/prompts/catalog_audit_ood_v1.json", "/content/catalog_audit_ood_v1.json"),
        ]
        downloads = [
            (f"{remote_out}/summary_9b.json", out_dir / "summary_9b.json"),
            (f"{remote_out}/generations_ood108_9b.jsonl", out_dir / "generations_ood108_9b.jsonl"),
        ]
        script_args = [
            "--manifest", "/content/frozen_discovery_manifest.json",
            "--ood-108", "/content/ood_neuroanatomy_108_v1.json",
            "--audit-ood", "/content/catalog_audit_ood_v1.json",
            "--out-dir", remote_out,
        ]
        if args.expected_manifest_sha:
            script_args.extend(["--expected-manifest-sha", args.expected_manifest_sha])
        packages = ()
    else:
        script = ROOT / "scripts/shame_axis/eval_ood_colab_27b.py"
        out_dir = RES_ROOT / "colab_27b"
        remote_out = "/content/out_p4a_eval27b"
        manifest = RES_ROOT / "frozen_discovery_manifest.json"
        assert manifest.exists(), f"Frozen manifest missing: {manifest}"
        uploads = [
            (common_hac, "/content/homology_and_audit_common.py"),
            (common_t3d, "/content/track3d_common.py"),
            (common_wbc, "/content/warm_boundaries_common.py"),
            (manifest, "/content/frozen_discovery_manifest.json"),
            (ROOT / "research/shame-axis/prompts/ood_neuroanatomy_108_v1.json", "/content/ood_neuroanatomy_108_v1.json"),
            (ROOT / "research/shame-axis/prompts/catalog_audit_ood_v1.json", "/content/catalog_audit_ood_v1.json"),
        ]
        downloads = [
            (f"{remote_out}/summary_27b.json", out_dir / "summary_27b.json"),
            (f"{remote_out}/generations_ood108_27b.jsonl", out_dir / "generations_ood108_27b.jsonl"),
        ]
        script_args = [
            "--manifest", "/content/frozen_discovery_manifest.json",
            "--ood-108", "/content/ood_neuroanatomy_108_v1.json",
            "--audit-ood", "/content/catalog_audit_ood_v1.json",
            "--out-dir", remote_out,
        ]
        if args.expected_manifest_sha:
            script_args.extend(["--expected-manifest-sha", args.expected_manifest_sha])
        packages = ("bitsandbytes",)

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[colab-4A:{args.mode}] Pre-run usage:\n{usage()}", flush=True)
    res = None
    last_err: Exception | None = None
    for attempt in range(max(1, args.retries)):
        if attempt > 0:
            wait_s = 25 * attempt
            print(f"[colab-4A:{args.mode}] Retry {attempt + 1}/{args.retries} after {wait_s}s...", flush=True)
            time.sleep(wait_s)
        cfg = ColabConfig(
            gpu=args.gpu,
            auth=args.auth,
            timeout_s=args.timeout,
            config_path=pathlib.Path(f"/tmp/colab-lsx-4a-{args.mode}.json"),
        )
        print(f"[colab-4A:{args.mode}] Launching on {args.gpu} -> {out_dir}", flush=True)
        try:
            res = run_session_job(
                script,
                cfg=cfg,
                session_name=f"lsx-4a-{args.mode}",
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
                print(f"[colab-4A:{args.mode}] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                continue
            raise

    print(f"[colab-4A:{args.mode}] Post-run usage:\n{usage()}", flush=True)
    print(f"[colab-4A:{args.mode}] Active sessions:\n{sessions()}", flush=True)
    if res is None and last_err is not None:
        raise last_err
    assert res is not None
    print(f"[colab-4A:{args.mode}] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
