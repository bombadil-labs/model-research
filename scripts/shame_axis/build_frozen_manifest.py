"""Assemble the canonical SHA-256 Frozen Discovery Manifest for Phase 4 Track 4A.

Combines strictly discovery-only artifacts from:
  - `$0` NDIF Discovery-Freeze (`discovery_freeze_ndif_*.json`, 5 models)
  - Colab L4 Discovery-Freeze (`discovery_freeze_colab.json`, 9B & 27B 131k SAEs + dense dirs)
into `research/shame-axis/results/homology_and_audit/frozen_discovery_manifest.json`,
and prints every individual artifact SHA-256 + canonical manifest SHA-256 for prereg locking!
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import homology_and_audit_common as hac

RES_ROOT = ROOT / "research/shame-axis/results/homology_and_audit"
FREEZE_DIR = RES_ROOT / "discovery_freeze"
OUT_PATH = RES_ROOT / "frozen_discovery_manifest.json"
OOD_108 = ROOT / "research/shame-axis/prompts/ood_neuroanatomy_108_v1.json"
AUDIT_OOD = ROOT / "research/shame-axis/prompts/catalog_audit_ood_v1.json"

NDIF_SLUGS = ("llama31_8b_it", "gemma2_9b_it", "gemma4_31b_it", "qwen3_32b", "qwen25_72b_it")


def main() -> int:
    ndif_models = {}
    for slug in NDIF_SLUGS:
        p = FREEZE_DIR / f"discovery_freeze_ndif_{slug}.json"
        assert p.exists(), f"Missing NDIF freeze file: {p}"
        ndif_models[slug] = hac.verify_frozen_manifest(p)

    colab_p = FREEZE_DIR / "discovery_freeze_colab.json"
    assert colab_p.exists(), f"Missing Colab freeze file: {colab_p}"
    colab_doc = hac.verify_frozen_manifest(colab_p)

    body = {
        "schema": "phase4a_frozen_discovery_manifest_v1",
        "frozen_before_any_ood_eval": True,
        "ood_108_sha256": hac.sha256_file(OOD_108),
        "catalog_audit_ood_sha256": hac.sha256_file(AUDIT_OOD),
        "catalog_audit_seed": hac.SEED_CATALOG_AUDIT,
        "ndif_models": ndif_models,
        "colab_models": {
            "gemma2_9b_it": colab_doc["gemma2_9b_it"],
            "gemma2_27b_it": colab_doc["gemma2_27b_it"],
        },
    }
    manifest_sha = hac.save_frozen_manifest(OUT_PATH, body)
    # Re-verify round-trip immediately!
    hac.verify_frozen_manifest(OUT_PATH, expected_manifest_sha256=manifest_sha)
    print(f"FROZEN MANIFEST WRITTEN & VERIFIED: {OUT_PATH}")
    print(f"MANIFEST_SHA256 = {manifest_sha}")
    print(f"OOD_108_SHA256  = {body['ood_108_sha256']}")
    print(f"AUDIT_OOD_SHA256= {body['catalog_audit_ood_sha256']}")
    for slug in NDIF_SLUGS:
        print(f"  NDIF {slug:16s} freeze_sha={ndif_models[slug]['manifest_sha256']}")
    print(f"  COLAB 9B+27B         freeze_sha={colab_doc['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
