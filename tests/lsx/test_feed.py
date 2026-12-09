"""Schema, chronology, and built-site link/anchor validation tests for research/feed.yaml."""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from sitegen.feed import (  # noqa: E402
    MAX_HEADLINE_LEN,
    VALID_KINDS,
    load_feed,
    resolve_feed_url,
    validate_feed_doc,
)

FEED_PATH = ROOT / "research" / "feed.yaml"
BLOB_PREFIX = "https://github.com/bombadil-labs/model-research/blob/main/"


def test_feed_schema_and_chronology():
    assert FEED_PATH.exists(), f"Missing feed file: {FEED_PATH}"
    doc = yaml.safe_load(FEED_PATH.read_text())
    errors = validate_feed_doc(doc)
    assert not errors, "research/feed.yaml validation errors:\n  - " + "\n  - ".join(errors)

    posts = doc["posts"]
    assert len(posts) >= 10, f"Expected at least 10 retroactive feed posts, got {len(posts)}"

    # Confirm loader succeeds and kinds/lengths are clean
    loaded = load_feed(ROOT)
    assert len(loaded["posts"]) == len(posts)
    for p in posts:
        assert p["kind"] in VALID_KINDS
        assert len(p["headline"].strip()) <= MAX_HEADLINE_LEN
        assert len(p["body"].strip()) >= 40
        # Verify any GitHub blob/main link points to a real committed file in this repo
        for lk in p["links"]:
            url = lk["url"].strip()
            if url.startswith(BLOB_PREFIX):
                rel = url[len(BLOB_PREFIX):].split("#")[0]
                assert (ROOT / rel).exists(), f"{p['id']}: dead GitHub blob link {url!r}"


def test_feed_validator_rejects_bad_entries():
    bad_doc = {
        "version": 1,
        "posts": [
            {
                "id": "2026-12-08-older",
                "date": "2026-12-08",
                "kind": "finding",
                "models": ["Gemma-2-9B-it"],
                "headline": "Valid older post",
                "body": "Concrete body text.",
                "links": [{"label": "Catalog", "url": "catalog/"}],
            },
            {
                "id": "2026-12-09-newer-out-of-order",
                "date": "2026-12-09",
                "kind": "invalid-kind",
                "models": [],
                "headline": "x" * (MAX_HEADLINE_LEN + 5),
                "body": "",
                "links": [{"label": "Bad", "url": "/leading-slash/"}],
            },
        ],
    }
    errs = validate_feed_doc(bad_doc)
    joined = "\n".join(errs)
    assert "newest-first" in joined
    assert "invalid kind" in joined
    assert "models" in joined
    assert "exceeds" in joined
    assert "body" in joined
    assert "clean site-relative" in joined


def test_resolve_feed_url_across_depths():
    assert resolve_feed_url("papers/absentials/", 0) == ("papers/absentials/index.html", False)
    assert resolve_feed_url("papers/absentials/", 1) == ("../papers/absentials/index.html", False)
    assert resolve_feed_url("catalog/#model-google-gemma-2-27b-it", 0) == (
        "catalog/index.html#model-google-gemma-2-27b-it",
        False,
    )
    assert resolve_feed_url("catalog/#model-google-gemma-2-27b-it", 1) == (
        "../catalog/index.html#model-google-gemma-2-27b-it",
        False,
    )
    assert resolve_feed_url("https://github.com/bombadil-labs/model-research/pull/27", 1) == (
        "https://github.com/bombadil-labs/model-research/pull/27",
        True,
    )


def test_feed_internal_links_and_anchors_exist_in_built_site(tmp_path: pathlib.Path):
    out = tmp_path / "site"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_pages.py"), "--out", str(out)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"build_pages failed:\n{proc.stderr}"

    doc = load_feed(ROOT)
    html_cache: dict[pathlib.Path, str] = {}

    for post in doc["posts"]:
        for lk in post["links"]:
            raw_url = lk["url"]
            for depth, base_dir in ((0, out), (1, out / "feed")):
                href, is_ext = resolve_feed_url(raw_url, depth)
                if is_ext:
                    continue
                target_rel, _, frag = href.partition("#")
                target_file = (base_dir / target_rel).resolve()
                assert target_file.is_file(), (
                    f"{post['id']} (depth={depth}): link {raw_url!r} -> {href!r} "
                    f"does not resolve to a built file ({target_file})"
                )
                if frag:
                    text = html_cache.setdefault(target_file, target_file.read_text())
                    assert re.search(rf'\bid="{re.escape(frag)}"', text), (
                        f"{post['id']}: anchor #{frag} not found in {target_file}"
                    )
