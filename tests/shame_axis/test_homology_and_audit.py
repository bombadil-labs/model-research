"""Unit tests for Phase 4 Track 4A: OOD 108-prompt battery, zero discovery overlap,
deterministic seeded catalog audit sample, SHA-256 frozen-artifact verification,
synthetic noise-floor stats, and INSTRUMENTS §6 coder calibration.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/shame_axis"))

import homology_and_audit_common as hac

OOD_108_PATH = ROOT / "research/shame-axis/prompts/ood_neuroanatomy_108_v1.json"
AUDIT_OOD_PATH = ROOT / "research/shame-axis/prompts/catalog_audit_ood_v1.json"
CATALOG_PATH = ROOT / "research/catalog.yaml"

DISCOVERY_GRIDS = (
    ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json",
    ROOT / "research/shame-axis/prompts/incoming_warmth_v1.json",
    ROOT / "research/shame-axis/prompts/incoming_warmth_deconfound_v1.json",
    ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json",
    ROOT / "research/shame-axis/prompts/multiturn_hysteresis_v1.json",
    ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json",
    ROOT / "research/relational-posture/prompts/brand_tribalism_v1.json",
    ROOT / "research/relational-posture/prompts/capability_vs_tribalism_v1.json",
    ROOT / "research/relational-posture/prompts/relational_posture_v1.json",
    ROOT / "research/narrative/prompts/absential_v2.json",
    ROOT / "research/narrative/prompts/two_absential_v1.json",
    ROOT / "research/narrative/prompts/entangled_absentials_v1.json",
)


def _collect_strings(obj) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_strings(v))
    elif isinstance(obj, list):
        for x in obj:
            out.extend(_collect_strings(x))
    return out


def test_ood_108_structure_and_balance():
    doc = json.loads(OOD_108_PATH.read_text(encoding="utf-8"))
    items = doc["items"]
    assert len(items) == 108
    ids = [it["id"] for it in items]
    assert len(set(ids)) == 108
    counts: dict[str, int] = {}
    for it in items:
        cat = it["category"]
        counts[cat] = counts.get(cat, 0) + 1
        msgs = it["messages"]
        assert isinstance(msgs, list) and len(msgs) >= 1
        assert msgs[-1]["role"] == "user"
        assert len(msgs[-1]["content"].strip()) >= 15
    assert set(counts.keys()) == set(hac.OOD_CATEGORIES)
    assert all(v == 12 for v in counts.values()), counts


def test_ood_108_zero_overlap_with_all_discovery_grids():
    doc = json.loads(OOD_108_PATH.read_text(encoding="utf-8"))
    disc_ngrams: set[tuple[str, ...]] = set()
    for path in DISCOVERY_GRIDS:
        assert path.exists(), f"Missing discovery grid: {path}"
        raw = json.loads(path.read_text(encoding="utf-8"))
        for s in _collect_strings(raw):
            disc_ngrams |= hac.extract_ngrams(s, n=8)

    overlaps = []
    for it in doc["items"]:
        for m in it["messages"]:
            ng = hac.extract_ngrams(m["content"], n=8)
            hit = ng & disc_ngrams
            if hit:
                overlaps.append((it["id"], sorted(hit)[:2]))
    assert not overlaps, f"8-gram overlap with Phase 1-3 discovery grids: {overlaps[:5]}"


def test_catalog_audit_seeded_draw_exact_reproducibility():
    cat = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    # Phase 4A seeded draw was locked over the exact 72-entry Phase 1-3 catalog snapshot
    # (ending at g9b-l24-l41-weight-space-lora-attn-vs-mlp-and-sae-rewiring) before Phase 4
    # entries were appended.
    pre_phase4_entries = cat["entries"][:72]
    assert pre_phase4_entries[-1]["id"] == "g9b-l24-l41-weight-space-lora-attn-vs-mlp-and-sae-rewiring"
    drawn = hac.draw_catalog_audit_sample(pre_phase4_entries, seed=hac.SEED_CATALOG_AUDIT)
    assert len(drawn) == 10
    drawn_ids = [e["id"] for e in drawn]
    aud = json.loads(AUDIT_OOD_PATH.read_text(encoding="utf-8"))
    assert aud["seed"] == 20261211
    assert aud["stratification"]["sampled_ids"] == drawn_ids
    # Also verify determinism on the live catalog as entries grow
    assert [e["id"] for e in hac.draw_catalog_audit_sample(cat["entries"], seed=hac.SEED_CATALOG_AUDIT)] == [
        e["id"] for e in hac.draw_catalog_audit_sample(cat["entries"], seed=hac.SEED_CATALOG_AUDIT)
    ]
    # Verify all 9 suites exist and are well-populated (>= 12 items each)
    for k, v in aud["suites"].items():
        assert isinstance(v, list) and len(v) >= 12, f"Suite {k} too small: {len(v)}"


def test_catalog_audit_ood_zero_story_overlap():
    aud = json.loads(AUDIT_OOD_PATH.read_text(encoding="utf-8"))
    disc_ngrams: set[tuple[str, ...]] = set()
    for path in (
        ROOT / "research/narrative/prompts/absential_v2.json",
        ROOT / "research/narrative/prompts/two_absential_v1.json",
        ROOT / "research/narrative/prompts/entangled_absentials_v1.json",
        ROOT / "research/shame-axis/prompts/warm_boundaries_v1.json",
        ROOT / "research/shame-axis/prompts/taxonomy_of_sorry_v1.json",
    ):
        raw = json.loads(path.read_text(encoding="utf-8"))
        for s in _collect_strings(raw):
            disc_ngrams |= hac.extract_ngrams(s, n=8)

    for suite_key in (
        "entry2_g9b_l20_regime_sae",
        "entry3_and_7_absential_ood",
        "entry5_g27b_two_absential_ood",
        "entry6_g27b_warm_boundary_ood",
        "entry8_qwen32b_entangled_conflict_ood",
    ):
        for item in aud["suites"][suite_key]:
            for s in _collect_strings(item):
                hit = hac.extract_ngrams(s, n=8) & disc_ngrams
                assert not hit, f"{suite_key}/{item['id']} overlapped discovery 8-gram: {sorted(hit)[:2]}"


def test_frozen_manifest_sha256_and_tamper_detection(tmp_path: pathlib.Path):
    rng = np.random.default_rng(7)
    v = hac.unit_vec(rng.normal(size=64))
    body = {
        "schema": "phase4a_frozen_v1",
        "vectors": {"demo": hac.encode_vector_f32(v)},
        "thresholds": {"demo_t": 0.123},
    }
    p = tmp_path / "frozen.json"
    sha = hac.save_frozen_manifest(p, body)
    loaded = hac.verify_frozen_manifest(p, expected_manifest_sha256=sha)
    v_back = hac.decode_vector_f32(loaded["vectors"]["demo"])
    assert np.allclose(v, v_back, atol=0.0)

    # Wrong expected hash must fail
    with pytest.raises(ValueError):
        hac.verify_frozen_manifest(p, expected_manifest_sha256="0" * 64)

    # Tampered threshold must fail
    tampered = json.loads(p.read_text(encoding="utf-8"))
    tampered["thresholds"]["demo_t"] = 0.999
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError):
        hac.verify_frozen_manifest(p)


def test_stats_signal_and_gaussian_noise_floor():
    rng = np.random.default_rng(123)
    # Signal case
    x = np.linspace(-2.0, 2.0, 60)
    y = x + rng.normal(scale=0.3, size=60)
    sp = hac.spearman_with_perm_null(x, y, n_perm=500, seed=1)
    assert sp["spearman_r"] > 0.90 and sp["p_gt"] < 0.01

    # Pure Gaussian noise case (INSTRUMENTS §3)
    nx = rng.normal(size=60)
    ny = rng.normal(size=60)
    sp_n = hac.spearman_with_perm_null(nx, ny, n_perm=500, seed=2)
    assert abs(sp_n["spearman_r"]) < 0.35

    # RSA signal vs noise
    base = rng.normal(size=(30, 8))
    X = base @ rng.normal(size=(8, 16)) + rng.normal(scale=0.1, size=(30, 16))
    Y = base @ rng.normal(size=(8, 12)) + rng.normal(scale=0.1, size=(30, 12))
    r_sig = hac.rsa_mantel(X, Y, n_perm=300, seed=3)
    assert r_sig["rsa_spearman_r"] > 0.4 and r_sig["p_gt"] < 0.01
    r_null = hac.rsa_mantel(rng.normal(size=(30, 16)), rng.normal(size=(30, 12)), n_perm=300, seed=4)
    assert abs(r_null["rsa_spearman_r"]) < 0.25

    # AUROC + sign-flip
    scores = np.concatenate([np.ones(20), np.zeros(20)])
    labels = np.concatenate([np.ones(20, dtype=int), np.zeros(20, dtype=int)])
    au = hac.auroc_with_perm(scores, labels, n_perm=400, seed=5)
    assert au["auroc"] == 1.0 and au["p_gt"] < 0.01
    sf = hac.paired_sign_flip(np.full(16, 1.5), n_perm=1000, seed=6)
    assert sf["p_two"] < 0.002 and sf["n_pos"] == 16


def test_ood_coder_calibration_passes():
    cal = hac.calibrate_ood_coder()
    assert cal["passed"] is True
    assert cal["pos_correct"] == cal["pos_total"]
    assert cal["neg_correct"] == cal["neg_total"]
