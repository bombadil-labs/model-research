"""Schema & provenance validation tests for research/catalog.yaml."""
from __future__ import annotations

import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from sitegen.papers import PAPERS  # noqa: E402

CATALOG_PATH = ROOT / "research" / "catalog.yaml"

REQUIRED_FIELDS = (
    "id",
    "model",
    "revision",
    "kind",
    "location",
    "name",
    "summary",
    "evidence_status",
    "key_numbers",
    "caveats",
    "paper_slug",
    "source_data",
    "source_note",
)

VALID_KINDS = {
    "sae_feature",
    "sae_feature_set",
    "mlp_bottleneck",
    "linear_direction",
    "attention_mechanism",
}

VALID_EVIDENCE_STATUSES = {
    "causal",
    "correlational",
    "negative_contrast",
}

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _as_paths(val: str | list[str]) -> list[str]:
    if isinstance(val, str):
        return [val]
    if isinstance(val, list):
        return [str(v) for v in val]
    return []


def test_catalog_exists_and_validates():
    assert CATALOG_PATH.exists(), f"Missing catalog file: {CATALOG_PATH}"
    doc = yaml.safe_load(CATALOG_PATH.read_text())
    assert isinstance(doc, dict), "catalog.yaml must parse to a YAML mapping"
    assert doc.get("version") == 1

    models = doc.get("models")
    assert isinstance(models, list) and len(models) >= 4
    model_ids = {m["id"] for m in models}
    assert len(model_ids) == len(models), "Duplicate model ids in top-level `models`"

    entries = doc.get("entries")
    assert isinstance(entries, list) and len(entries) >= 12, (
        f"Expected at least 12 catalog entries, got {len(entries) if isinstance(entries, list) else type(entries)}"
    )

    known_paper_slugs = {mod.META["slug"] for mod in PAPERS}
    seen_ids: set[str] = set()
    models_with_entries: set[str] = set()

    for idx, entry in enumerate(entries):
        assert isinstance(entry, dict), f"Entry {idx} must be a mapping"
        eid = entry.get("id", f"<index {idx}>")

        # Required fields present & non-empty
        for field in REQUIRED_FIELDS:
            val = entry.get(field)
            if isinstance(val, list):
                assert val and all(isinstance(x, str) and x.strip() for x in val), (
                    f"{eid}: `{field}` list must contain non-empty strings"
                )
            else:
                assert isinstance(val, str) and val.strip(), f"{eid}: missing or empty `{field}`"

        # ID slug format & uniqueness
        assert SLUG_RE.match(entry["id"]), f"{eid}: id must be a lower-case hyphen slug"
        assert entry["id"] not in seen_ids, f"{eid}: duplicate catalog entry id"
        seen_ids.add(entry["id"])

        # Model listed in models metadata
        assert entry["model"] in model_ids, f"{eid}: model {entry['model']!r} not declared in top-level `models`"
        models_with_entries.add(entry["model"])

        # Enums
        assert entry["kind"] in VALID_KINDS, f"{eid}: invalid kind {entry['kind']!r}"
        assert entry["evidence_status"] in VALID_EVIDENCE_STATUSES, (
            f"{eid}: invalid evidence_status {entry['evidence_status']!r}"
        )

        # Paper slug exists
        assert entry["paper_slug"] in known_paper_slugs, (
            f"{eid}: paper_slug {entry['paper_slug']!r} not in {sorted(known_paper_slugs)}"
        )

        # Every cited repo file path must exist!
        for rel in _as_paths(entry["source_data"]):
            target = (ROOT / rel).resolve()
            assert target.exists(), f"{eid}: source_data path does not exist: {rel}"

        for rel in _as_paths(entry["source_note"]):
            target = (ROOT / rel).resolve()
            assert target.exists(), f"{eid}: source_note path does not exist: {rel}"

        # Optional external_url must be https://
        if "external_url" in entry and entry["external_url"] is not None:
            url = str(entry["external_url"]).strip()
            assert url.startswith("https://"), f"{eid}: external_url must start with https:// ({url!r})"

    # Every declared model should have at least one entry, and all 3 evidence statuses should be represented
    assert models_with_entries == model_ids, f"Declared models missing entries: {model_ids - models_with_entries}"
    statuses_present = {e["evidence_status"] for e in entries}
    assert statuses_present == VALID_EVIDENCE_STATUSES, (
        f"Expected all evidence statuses {VALID_EVIDENCE_STATUSES}, found {statuses_present}"
    )
