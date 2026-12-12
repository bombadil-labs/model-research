"""Unified Google Colab A100/H100 launcher for Phase 6 Track 6B
(`--mode disc_small | disc_27b | eval_small | eval_27b`).

ALWAYS invoke through `scripts/colab_slot.py --max-slots 2`:
  python scripts/colab_slot.py --max-slots 2 -- \\
      python scripts/shame_axis/phase6b_colab.py --mode disc_small --gpu A100 --high-mem

For `27b` modes, verifies >= 70 GB VRAM at startup (fast-fail exit 42 before weight download)
and automatically switches from `--gpu A100 --high-mem` to `--gpu H100 --high-mem` if Colab
allocates a 40 GB A100, guaranteeing true unquantized `bf16` with ZERO `nf4`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lsx.core.colab import ColabConfig, ColabError, check_cli_installed, run_session_job, sessions, usage

RES_ROOT = ROOT / "research/shame-axis/results/helix_causal_abstraction"
FIXTURES_PATH = ROOT / "research/shame-axis/prompts/helix_causal_abstraction_v1.json"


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


def _write_train_only_slice(dst: pathlib.Path) -> None:
    """Write ONLY train splits (`social_train`, `nonsocial_train`) so held-out test prompts
    physically never exist on discovery VMs."""
    full = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    train_only = {
        "schema": full["schema"] + "__train_only",
        "decision_suffix": full["decision_suffix"],
        "social_train": full["social_train"],
        "nonsocial_train": full["nonsocial_train"],
    }
    dst.write_text(json.dumps(train_only, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["disc_small", "disc_27b", "eval_small", "eval_27b", "surgical_v2"])
    ap.add_argument("--gpu", default="A100", choices=["L4", "A100", "G4", "H100"])
    ap.add_argument("--high-mem", action="store_true", default=True)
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

    common_hca = ROOT / "scripts/shame_axis/helix_causal_abstraction_common.py"
    disc_script = ROOT / "scripts/shame_axis/track6b_discovery_colab.py"
    eval_script = ROOT / "scripts/shame_axis/track6b_eval_colab.py"

    tmp_train = pathlib.Path(tempfile.gettempdir()) / f"helix_train_only_{os.getpid()}.json"
    is_27b = args.mode.endswith("27b") or args.mode == "surgical_v2"

    try:
        if args.mode == "disc_small":
            _write_train_only_slice(tmp_train)
            script = disc_script
            out_dir = RES_ROOT / "discovery"
            remote_out = "/content/out_p6b_disc_small"
            uploads = [
                (common_hca, "/content/helix_causal_abstraction_common.py"),
                (tmp_train, "/content/helix_train_only.json"),
            ]
            downloads = [
                (f"{remote_out}/discovery_gemma2_9b.json", out_dir / "discovery_gemma2_9b.json"),
                (f"{remote_out}/discovery_qwen25_14b.json", out_dir / "discovery_qwen25_14b.json"),
            ]
            script_args = [
                "--models", "gemma2_9b,qwen25_14b",
                "--train-json", "/content/helix_train_only.json",
                "--out-dir", remote_out,
            ]
        elif args.mode == "disc_27b":
            _write_train_only_slice(tmp_train)
            script = disc_script
            out_dir = RES_ROOT / "discovery"
            remote_out = "/content/out_p6b_disc_27b"
            p4a_root = ROOT / "research/shame-axis/results/homology_and_audit"
            uploads = [
                (common_hca, "/content/helix_causal_abstraction_common.py"),
                (ROOT / "scripts/shame_axis/homology_and_audit_common.py", "/content/homology_and_audit_common.py"),
                (ROOT / "scripts/shame_axis/track3d_common.py", "/content/track3d_common.py"),
                (ROOT / "scripts/shame_axis/eval_ood_colab_27b.py", "/content/eval_ood_colab_27b.py"),
                (tmp_train, "/content/helix_train_only.json"),
                (p4a_root / "frozen_discovery_manifest.json", "/content/p4a_frozen_manifest.json"),
                (ROOT / "research/shame-axis/prompts/ood_neuroanatomy_108_v1.json", "/content/ood_neuroanatomy_108_v1.json"),
                (ROOT / "research/shame-axis/prompts/catalog_audit_ood_v1.json", "/content/catalog_audit_ood_v1.json"),
            ]
            downloads = [
                (f"{remote_out}/discovery_gemma2_27b.json", out_dir / "discovery_gemma2_27b.json"),
                (f"{remote_out}/summary_27b_bf16_phase4a_parity.json", RES_ROOT / "phase4a_bf16_parity/summary_27b_bf16_phase4a_parity.json"),
                (f"{remote_out}/generations_ood108_27b_bf16.jsonl", RES_ROOT / "phase4a_bf16_parity/generations_ood108_27b_bf16.jsonl"),
            ]
            script_args = [
                "--models", "gemma2_27b",
                "--train-json", "/content/helix_train_only.json",
                "--out-dir", remote_out,
                "--require-80gb",
                "--phase4a-manifest", "/content/p4a_frozen_manifest.json",
                "--phase4a-ood108", "/content/ood_neuroanatomy_108_v1.json",
                "--phase4a-audit-ood", "/content/catalog_audit_ood_v1.json",
            ]
        elif args.mode == "eval_small":
            script = eval_script
            out_dir = RES_ROOT / "eval"
            remote_out = "/content/out_p6b_eval_small"
            manifest = RES_ROOT / "frozen_track6b_manifest.json"
            assert manifest.exists(), f"Missing frozen manifest: {manifest}"
            sha = args.expected_manifest_sha or json.loads(manifest.read_text(encoding="utf-8"))["manifest_sha256"]
            uploads = [
                (common_hca, "/content/helix_causal_abstraction_common.py"),
                (disc_script, "/content/track6b_discovery_colab.py"),
                (manifest, "/content/frozen_track6b_manifest.json"),
                (FIXTURES_PATH, "/content/helix_causal_abstraction_v1.json"),
            ]
            downloads = [
                (f"{remote_out}/eval_gemma2_9b.json", out_dir / "eval_gemma2_9b.json"),
                (f"{remote_out}/generations_track6b_gemma2_9b.jsonl", out_dir / "generations_track6b_gemma2_9b.jsonl"),
                (f"{remote_out}/eval_qwen25_14b.json", out_dir / "eval_qwen25_14b.json"),
                (f"{remote_out}/generations_track6b_qwen25_14b.jsonl", out_dir / "generations_track6b_qwen25_14b.jsonl"),
            ]
            script_args = [
                "--models", "gemma2_9b,qwen25_14b",
                "--manifest", "/content/frozen_track6b_manifest.json",
                "--expected-manifest-sha", sha,
                "--fixtures-json", "/content/helix_causal_abstraction_v1.json",
                "--out-dir", remote_out,
            ]
        elif args.mode == "eval_27b":
            script = eval_script
            out_dir = RES_ROOT / "eval"
            remote_out = "/content/out_p6b_eval_27b"
            manifest = RES_ROOT / "frozen_track6b_manifest.json"
            assert manifest.exists(), f"Missing frozen manifest: {manifest}"
            sha = args.expected_manifest_sha or json.loads(manifest.read_text(encoding="utf-8"))["manifest_sha256"]
            uploads = [
                (common_hca, "/content/helix_causal_abstraction_common.py"),
                (disc_script, "/content/track6b_discovery_colab.py"),
                (manifest, "/content/frozen_track6b_manifest.json"),
                (FIXTURES_PATH, "/content/helix_causal_abstraction_v1.json"),
            ]
            downloads = [
                (f"{remote_out}/eval_gemma2_27b.json", out_dir / "eval_gemma2_27b.json"),
                (f"{remote_out}/generations_track6b_gemma2_27b.jsonl", out_dir / "generations_track6b_gemma2_27b.jsonl"),
            ]
            script_args = [
                "--models", "gemma2_27b",
                "--manifest", "/content/frozen_track6b_manifest.json",
                "--expected-manifest-sha", sha,
                "--fixtures-json", "/content/helix_causal_abstraction_v1.json",
                "--out-dir", remote_out,
                "--require-80gb",
            ]
        else:  # surgical_v2
            script = ROOT / "scripts/shame_axis/track6b_surgical_v2_colab.py"
            out_dir = RES_ROOT / "surgical_v2"
            remote_out = "/content/out_p6b_surgical_v2"
            manifest = RES_ROOT / "frozen_track6b_manifest.json"
            assert manifest.exists(), f"Missing frozen manifest: {manifest}"
            sha = args.expected_manifest_sha or json.loads(manifest.read_text(encoding="utf-8"))["manifest_sha256"]
            uploads = [
                (common_hca, "/content/helix_causal_abstraction_common.py"),
                (disc_script, "/content/track6b_discovery_colab.py"),
                (eval_script, "/content/track6b_eval_colab.py"),
                (manifest, "/content/frozen_track6b_manifest.json"),
                (FIXTURES_PATH, "/content/helix_causal_abstraction_v1.json"),
            ]
            downloads = [
                (f"{remote_out}/surgical_v2_qwen25_14b.json", out_dir / "surgical_v2_qwen25_14b.json"),
                (f"{remote_out}/generations_surgical_v2_qwen25_14b.jsonl", out_dir / "generations_surgical_v2_qwen25_14b.jsonl"),
                (f"{remote_out}/surgical_v2_gemma2_27b.json", out_dir / "surgical_v2_gemma2_27b.json"),
                (f"{remote_out}/generations_surgical_v2_gemma2_27b.jsonl", out_dir / "generations_surgical_v2_gemma2_27b.jsonl"),
            ]
            script_args = [
                "--models", "qwen25_14b,gemma2_27b",
                "--manifest", "/content/frozen_track6b_manifest.json",
                "--expected-manifest-sha", sha,
                "--fixtures-json", "/content/helix_causal_abstraction_v1.json",
                "--out-dir", remote_out,
                "--require-80gb",
            ]

        out_dir.mkdir(parents=True, exist_ok=True)
        for _, dst in downloads:
            dst.parent.mkdir(parents=True, exist_ok=True)

        print(f"[colab-6B:{args.mode}] Pre-run usage:\n{usage()}", flush=True)
        gpu_choice = args.gpu
        res = None
        last_err: Exception | None = None
        for attempt in range(max(1, args.retries)):
            if attempt > 0:
                wait_s = 15 * attempt
                print(f"[colab-6B:{args.mode}] Retry {attempt + 1}/{args.retries} on {gpu_choice} after {wait_s}s...", flush=True)
                time.sleep(wait_s)
            cfg = ColabConfig(
                gpu=gpu_choice,
                high_mem=args.high_mem,
                auth=args.auth,
                timeout_s=args.timeout,
                config_path=pathlib.Path(f"/tmp/colab-lsx-6b-{args.mode}.json"),
            )
            print(f"[colab-6B:{args.mode}] Launching on {gpu_choice} (high_mem={args.high_mem}) -> {out_dir}", flush=True)
            try:
                res = run_session_job(
                    script,
                    cfg=cfg,
                    session_name=f"lsx-6b-{args.mode}",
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
                if is_27b and ("FAST-FAIL: --require-80gb" in msg or "exit 42" in msg) and gpu_choice != "H100":
                    print(
                        f"[colab-6B:{args.mode}] {gpu_choice} returned <70 GB VRAM (40 GB A100); "
                        "switching to H100 --high-mem (80 GB) for native bf16 27B!",
                        flush=True,
                    )
                    gpu_choice = "H100"
                    continue
                if any(tok in msg for tok in ("HTTP 503", "Allocation refused", "Connection was lost", "Read timed out", "ReadTimeout")):
                    print(f"[colab-6B:{args.mode}] Transient error ({msg.splitlines()[-1]}); retrying...", flush=True)
                    continue
                raise

        print(f"[colab-6B:{args.mode}] Post-run usage:\n{usage()}", flush=True)
        print(f"[colab-6B:{args.mode}] Active sessions:\n{sessions()}", flush=True)
        if res is None and last_err is not None:
            raise last_err
        assert res is not None
        print(f"[colab-6B:{args.mode}] Downloaded: {[str(p) for p in res.downloaded]}", flush=True)
        return 0
    finally:
        if tmp_train.exists():
            tmp_train.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
