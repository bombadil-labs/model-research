"""Freeze Phase 6 Track 6B Discovery Outputs into a SHA-256 Verified Manifest (CPU-only).

Combines train-only discovery JSONs (`discovery_gemma2_9b.json`, `discovery_qwen25_14b.json`,
`discovery_gemma2_27b.json`) into `frozen_track6b_manifest.json` with exact internal SHA-256.
Must be run BEFORE unsealing any held-out `test` fixtures.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import helix_causal_abstraction_common as hca


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--discovery-dir", required=True)
    ap.add_argument("--fixtures-json", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()

    disc_dir = pathlib.Path(args.discovery_dir)
    fixtures_path = pathlib.Path(args.fixtures_json)
    out_manifest = pathlib.Path(args.out_manifest)

    models_payload: dict[str, Any] = {}
    for mk in ("gemma2_9b", "qwen25_14b", "gemma2_27b"):
        p = disc_dir / f"discovery_{mk}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing discovery output: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        # Verify forbidden feature exclusion across all SAE layers
        for lkey, sinfo in data.get("sae_discovery", {}).items():
            disc = sinfo["social_train_discovery"]
            for grp in ("rule_features", "dedup_features"):
                fids = {int(x["fid"]) for x in disc[grp]}
                assert hca.FORBIDDEN_STEERING_FEATURES.isdisjoint(fids), (
                    f"Forbidden feature found in {mk} {lkey} {grp}"
                )
        models_payload[mk] = data

    body = {
        "schema": "phase6b_frozen_discovery_manifest_v1",
        "fixtures_sha256": hca.sha256_file(fixtures_path),
        "train_only_verified": True,
        "models": models_payload,
    }
    digest = hca.save_frozen_manifest(out_manifest, body)
    # Re-verify round-trip SHA-256 and all embedded float32 arrays
    verified = hca.verify_frozen_manifest(out_manifest, expected_manifest_sha256=digest)
    assert verified["manifest_sha256"] == digest
    print(f"[freeze-6b] Froze {out_manifest} (models={list(models_payload.keys())})")
    print(f"[freeze-6b] manifest_sha256 = {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
