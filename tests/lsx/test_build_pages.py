"""End-to-end tests for scripts/build_pages.py and the two-layer editorial publication."""
from __future__ import annotations

import html
from html.parser import HTMLParser
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

LAYER1_BANNED_JARGON = [
    r"\bnats\b",
    r"\blog-odds\b",
    r"\blogp\b",
    r"\bLOAO\b",
    r"\bLOTO\b",
    r"\bLODO\b",
    r"\bJumpReLU\b",
    r"\bpass-through\b",
    r"\boff-diag\b",
    r"\bcosine\b",
    r"\bresidual stream\b",
    r"\bunembedding\b",
    r"\bf14816\b",
    r"\bf6758\b",
    r"\bsoftcap\b",
]


def _strip_tags(html_text: str) -> str:
    text = re.sub(r"<script.*?</script>", " ", html_text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def test_build_pages_renders_two_layer_site_and_valid_links(tmp_path: pathlib.Path):
    out = tmp_path / "site"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_pages.py"), "--out", str(out)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"build_pages failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    slugs = ["phase6-wrapup", "phase5-wrapup", "phase4-wrapup", "phase3-wrapup", "phase2-wrapup", "phase1-wrapup", "conscription-override", "taxonomy-of-sorry", "relational-posture", "narrative-scale", "absentials"]
    layer1_pages = [
        out / "index.html",
        out / "feed" / "index.html",
        out / "papers" / "index.html",
        *[out / "papers" / s / "index.html" for s in slugs],
    ]
    layer2_tech_pages = [out / "papers" / s / "technical" / "index.html" for s in slugs]
    catalog_page = out / "catalog" / "index.html"
    ledger_pages = [
        out / "shame-axis" / "index.html",
        out / "narrative" / "index.html",
        out / "relational-posture" / "index.html",
    ]
    all_pages = layer1_pages + layer2_tech_pages + [catalog_page] + ledger_pages

    for page in all_pages:
        assert page.exists(), f"Missing built page: {page}"
        text = page.read_text()
        assert len(text) > 1200, f"Unexpectedly small page: {page}"
        # Every relative internal href (excluding http/https/anchors/mailto) must resolve to an existing file
        for href in re.findall(r'href="([^"]+)"', text):
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target_rel = href.split("#")[0]
            if not target_rel:
                continue
            resolved = (page.parent / target_rel).resolve()
            assert resolved.exists(), f"Broken internal link {href!r} in {page} -> {resolved}"

    # Every story page must contain plain-English SVG visuals and link to its technical deep-cut (top & bottom)
    for s in slugs:
        story_html = (out / "papers" / s / "index.html").read_text()
        assert "<svg " in story_html, f"Expected editorial SVG in story page {s}"
        assert story_html.count('href="technical/index.html"') >= 2, (
            f"Expected top & bottom technical deep-cut links in papers/{s}/index.html"
        )

        tech_html = (out / "papers" / s / "technical" / "index.html").read_text()
        assert "<svg " in tech_html, f"Expected scientific SVG figures in technical page {s}"
        assert tech_html.count('href="../index.html"') >= 2, (
            f"Expected top & bottom back-to-story links in papers/{s}/technical/index.html"
        )

    # Layer 1 pages must remain free of unexplained mechinterp jargon
    for page in layer1_pages:
        visible = _strip_tags(page.read_text())
        for pat in LAYER1_BANNED_JARGON:
            m = re.search(pat, visible, flags=re.I)
            assert m is None, f"Found banned Layer 1 jargon {m.group(0)!r} in {page}"

    # Verify latest merged findings appear on Taxonomy technical deep-cut
    tos_tech = (out / "papers" / "taxonomy-of-sorry" / "technical" / "index.html").read_text()
    for needle in ("f14816", "f6758", "252.7", "23/24", "0/24", "bridge_summary.json", "followup_summary.json"):
        assert needle in tos_tech, f"Expected {needle!r} in taxonomy-of-sorry technical deep-cut"

    # Verify epistemic grounding & outbound lineage links on landing page and every story page
    index_html = (out / "index.html").read_text()
    for needle in (
        "mechanistic interpretability",
        "transformer-circuits.pub",
        "neelnanda.io/mechanistic-interpretability/glossary",
        "huggingface.co/google/gemma-scope-9b-it-res",
        "catalog/index.html",
    ):
        assert needle in index_html, f"Expected grounding reference {needle!r} on index.html"

    for s in slugs:
        story_html = (out / "papers" / s / "index.html").read_text()
        assert "mechanistic interpretability" in story_html.lower(), f"Missing mechinterp grounding on papers/{s}"
        assert "transformer-circuits.pub" in story_html, f"Missing Transformer Circuits link on papers/{s}"

    # Verify PR #23 cross-family + L27/L28 flip findings on conscription-override (story + technical)
    co_story = (out / "papers" / "conscription-override" / "index.html").read_text()
    for needle in ("Qwen3-8B", "Llama-3.1-8B", "21/24", "8/24", "23/24"):
        assert needle in co_story, f"Expected {needle!r} in conscription-override story"

    co_tech = (out / "papers" / "conscription-override" / "technical" / "index.html").read_text()
    for needle in (
        "Qwen3-8B",
        "Llama-3.1-8B-Instruct",
        "L28_reimpose_2.0x",
        "L27+L28_prefill_1.0x",
        "conscription_override_crossfamily.md",
        "thinking_generations.jsonl",
    ):
        assert needle in co_tech, f"Expected {needle!r} in conscription-override technical deep-cut"

    # Verify /catalog/ page renders models, filter buttons, badges, and key entries
    cat_html = catalog_page.read_text()
    for needle in (
        "google/gemma-2-9b-it",
        "Qwen/Qwen3-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "google/gemma-2-2b",
        "badge-causal",
        "badge-correlational",
        "badge-negative",
        "filter-btn",
        "f14816",
        "f2833",
        "f6758",
        "research/catalog.yaml",
    ):
        assert needle in cat_html, f"Expected {needle!r} in catalog/index.html"

    # Verify ledgers are clearly labeled as technical claims ledgers with transparent historical notes
    for page in ledger_pages:
        text = page.read_text()
        assert "TECHNICAL CLAIMS LEDGER" in text
    assert "Historical folder research/shame-axis/" in (out / "shame-axis" / "index.html").read_text()
    assert "Historical folder research/shame-axis/" in index_html

    # Verify flat Lab Notebook + elevated Model Circuit Catalog taxonomy on / and /papers/
    for needle in (
        "Model Circuit Catalog",
        "Lab Notebook",
        "Conversational Reflexes",
        "Narrative &amp; Implicit States",
        "Confirmatory Essay",
        "Active Scaling Study",
        "catalog/index.html#model-google-gemma-2-9b-it",
        "catalog/index.html#model-qwen-qwen3-8b",
        "catalog/index.html#model-meta-llama-llama-3-1-8b-instruct",
        "Ledgers &amp; Verification",
    ):
        assert needle in index_html, f"Expected Lab Notebook / Catalog element {needle!r} on index.html"
    assert "research line" not in index_html.lower()
    assert "research line" not in (out / "shame-axis" / "index.html").read_text().lower()

    papers_html = (out / "papers" / "index.html").read_text()
    for needle in (
        "Flat Lab Notebook",
        "Conversational Reflexes",
        "Narrative &amp; Implicit States",
        "Confirmatory Essay",
        "Active Scaling Study",
    ):
        assert needle in papers_html, f"Expected {needle!r} on papers/index.html"

    # Verify Absential v2 2B -> 9B -> 27B scaling + Wave 1 SAE/plateau follow-ups
    abs_story = (out / "papers" / "absentials" / "index.html").read_text()
    for needle in ("Gemma-2-9B (raw base)", "Gemma-2-27B", "21 of 24", "34.8%", "narrative-scale/index.html", "0.878"):
        assert needle in abs_story, f"Expected {needle!r} in absentials story"
    abs_tech = (out / "papers" / "absentials" / "technical" / "index.html").read_text()
    for needle in (
        "absential_v2_scaling_result.md",
        "g9b_it/results.json",
        "g9b_base/results.json",
        "g27b_it/results.json",
        "+0.233",
        "+0.413",
        "absential_v2_sae_9b_summary.json",
        "0.0104",
        "0.878",
    ):
        assert needle in abs_tech, f"Expected {needle!r} in absentials technical deep-cut"

    # Verify new Wave 1 Narrative Scale Synthesis essay & technical deep-cut (PR #31 & PR #32)
    ns_story = (out / "papers" / "narrative-scale" / "index.html").read_text()
    for needle in ("94&ndash;98%", "29 of 32", "17&times;", "0.88", "0.0%", "Neutral-Prior Paradox"):
        assert needle in ns_story, f"Expected {needle!r} in narrative-scale story"
    ns_tech = (out / "papers" / "narrative-scale" / "technical" / "index.html").read_text()
    for needle in (
        "+0.944",
        "0.0002",
        "0.9929",
        "0.878",
        "0.0104",
        "narrative_math_scale_revisit_9b_27b.md",
        "rg_scale_revisit_9b_27b.md",
        "g9b-l16-l28-rotate-law-l9-operator",
        "g27b-l17-l45-depth-rg-absential-plateau",
    ):
        assert needle in ns_tech, f"Expected {needle!r} in narrative-scale technical deep-cut"
    for needle in (
        "g9b-l16-l20-entity-absential-circuit",
        "g9b-l24-l36-domain-general-tension",
        "g9b-base-l18-l24-absential-split",
        "g27b-l16-l24-absential-circuit",
    ):
        assert needle in cat_html, f"Expected {needle!r} in catalog/index.html"

    # Verify Phase 6 Wrap-Up field guide, technical replication table, homepage feature & Phase 7 bridge links
    assert "Phase 6 Wrap-Up:" in index_html
    assert 'href="papers/phase6-wrapup/index.html"' in index_html
    p6_story = (out / "papers" / "phase6-wrapup" / "index.html").read_text()
    for needle in (
        "Phase 6 Wrap-Up",
        "80.20 CU",
        "736.44 CU",
        "7 of 7",
        "PHASE6_WRAPUP.md",
        "RESEARCH_BACKLOG.md",
        "remembered_social_pressure_vs_truth.md",
        "128 of 128",
        "48 of 48",
        "Goldilocks",
        "Adversarial Audit Transparency",
        "Holm-Bonferroni",
    ):
        assert needle in p6_story, f"Expected {needle!r} in phase6-wrapup story"
    p6_tech = (out / "papers" / "phase6-wrapup" / "technical" / "index.html").read_text()
    for needle in (
        "e715f2fb",
        "f9551ba1",
        "2bd4ba58",
        "962f21a8",
        "80.20 CU",
        "736.44 CU",
        "Pre-Phase 7 Adversarial Audit Caveats",
        "35.5%",
        "0/8",
        "g4-31b-kegan-helix-policy-c-and-contrarian-reactance",
        "cross-family-k4-judge-blindness-c-to-a-and-b-to-c",
        "cross-family-rung-next-coordination-subspace-reuse",
        "g27b-native-bf16-phase4a-parity-and-rotation",
        "qwen14b-l29-l36-helix-rule-u0-causal-abstraction",
        "g27b-dedup-heads-selective-c-to-a-and-null-c-to-b",
        "cross-family-narrative-scaffold-withdrawal-kv-carryover",
        "g9b-mid-late-attn-lora-geometric-rotation-pareto",
        "llama8b-goldilocks-geometric-rotation-pareto-break",
    ):
        assert needle in p6_tech, f"Expected {needle!r} in phase6-wrapup technical reference"

    # Verify Phase 5 Wrap-Up field guide, technical replication table, homepage feature & Phase 6 bridge links
    assert "Phase 5 Wrap-Up:" in index_html
    assert 'href="papers/phase5-wrapup/index.html"' in index_html
    p5_story = (out / "papers" / "phase5-wrapup" / "index.html").read_text()
    for needle in (
        "Phase 5 Wrap-Up",
        "~6.82 CU",
        "~816.32 CU",
        "9 of 9",
        "PHASE5_WRAPUP.md",
        "PHASE6_CHARTER.md",
        "two_walls_steering_snapback.md",
        "42.6",
        "640 of 640",
        "60 of 64",
    ):
        assert needle in p5_story, f"Expected {needle!r} in phase5-wrapup story"
    p5_tech = (out / "papers" / "phase5-wrapup" / "technical" / "index.html").read_text()
    for needle in (
        "52b3edef",
        "80f9559e",
        "4972809a",
        "~6.82 CU",
        "~816.32 CU",
        "gemma4-31b-subject-object-3part-rotation",
        "gemma2-9b-shared-4cue-involvement-gate-loco",
        "cross-family-naming-the-cue-decoupling-operator",
        "g9b-narrative-container-ownership-interaction",
        "qwen25-72b-self-attribution-minimal-pair-gate",
        "g9b-l31-f14026-f92307-perform-minus-depict-operator",
        "g9b-base-vs-it-sculpted-subject-bifurcation",
        "g9b-l20-l31-131k-literary-thread-binding-obs",
        "cross-family-cyclic-closure-and-harsh-suppression-rebound",
        "cross-family-t6-t10-extinction-plateau-and-reinstatement",
    ):
        assert needle in p5_tech, f"Expected {needle!r} in phase5-wrapup technical reference"

    # Verify Phase 4 Wrap-Up field guide, technical replication table, homepage feature & backlog links
    assert "Phase 4 Wrap-Up:" in index_html
    assert 'href="papers/phase4-wrapup/index.html"' in index_html
    p4_story = (out / "papers" / "phase4-wrapup" / "index.html").read_text()
    for needle in (
        "Phase 4 Wrap-Up",
        "~10.58 CU",
        "823.14 CU",
        "10 of 10",
        "PHASE4_WRAPUP.md",
        "RESEARCH_BACKLOG.md",
        "16 of 16",
        "88.0%",
        "6 of 6",
    ):
        assert needle in p4_story, f"Expected {needle!r} in phase4-wrapup story"
    p4_tech = (out / "papers" / "phase4-wrapup" / "technical" / "index.html").read_text()
    for needle in (
        "289063ae",
        "823.14 CU",
        "~10.58 CU",
        "~19.69 CU",
        "g27b-l22-l34-matched-131k-homology-and-scale-splitting",
        "cross-family-ood-rsa-and-catalog-survival-audit",
        "g9b-turn5-carryover-three-channel-kv-knockout-localization",
        "g9b-l12-l41-mid-late-lora-multiturn-hysteresis-transfer",
        "g9b-r4-l16-l24-deconfounded-sae-primitive-composition",
        "qwen3-32b-causal-think-binding-constraint-swap",
        "multimodel-orchestrator-worker-verdict-vs-pressure-handoff",
        "pregen-frozen-circuit-telemetry-double-dissociation-and-routing",
    ):
        assert needle in p4_tech, f"Expected {needle!r} in phase4-wrapup technical reference"

    # Verify Phase 3 Wrap-Up field guide, technical replication table, homepage feature & backlog links
    assert "Phase 3 Wrap-Up:" in index_html
    assert 'href="papers/phase3-wrapup/index.html"' in index_html
    p3_story = (out / "papers" / "phase3-wrapup" / "index.html").read_text()
    for needle in (
        "Phase 3 Wrap-Up",
        "~14.94 CU",
        "L40H12",
        "PHASE3_WRAPUP.md",
        "RESEARCH_BACKLOG.md",
        "Two Walls",
        "12 of 12",
    ):
        assert needle in p3_story, f"Expected {needle!r} in phase3-wrapup story"
    p3_tech = (out / "papers" / "phase3-wrapup" / "technical" / "index.html").read_text()
    for needle in (
        "L40H12",
        "f14816",
        "f14357",
        "~14.94 CU",
        "~841.48 CU",
        "g9b-base-l28-l41-pretrained-homeostatic-wall",
        "g9b-l24-l41-weight-space-lora-attn-vs-mlp-and-sae-rewiring",
        "qwen3-32b-l45-story-end-conflict-and-thinking-winwin-wiring",
        "g9b-l20-l31-sae-multiturn-hysteresis-and-self-enactment",
    ):
        assert needle in p3_tech, f"Expected {needle!r} in phase3-wrapup technical reference"

    # Verify Phase 2 Wrap-Up field guide, technical replication table, homepage feature & feed dispatch
    assert "Phase 2 Wrap-Up:" in index_html
    assert 'href="papers/phase2-wrapup/index.html"' in index_html
    p2_story = (out / "papers" / "phase2-wrapup" / "index.html").read_text()
    for needle in (
        "Phase 2 Wrap-Up",
        "95.5%",
        "0.0%",
        "L40H12",
        "Warm Grounded Boundaries",
        "PHASE2_WRAPUP.md",
        "story_a_relational_circuits.md",
        "story_b_homeostatic_steering_wall.md",
    ):
        assert needle in p2_story, f"Expected {needle!r} in phase2-wrapup story"
    p2_tech = (out / "papers" / "phase2-wrapup" / "technical" / "index.html").read_text()
    for needle in (
        "L40H12",
        "f16145",
        "f14816",
        "f6758",
        "f74190",
        "f57528",
        "R4_clamp",
        "~34.06 CU",
        "g9b-l28-l41-universal-cancellation-heads-and-law-l9-null",
        "g27b-l18-l34-warm-boundary-131k-sae-and-r4-orth-steering",
    ):
        assert needle in p2_tech, f"Expected {needle!r} in phase2-wrapup technical reference"

    # Verify Phase 1 Wrap-Up field guide, technical replication table, homepage feature & feed dispatch
    assert "Start here: Phase 1 Wrap-Up" in index_html
    assert 'href="papers/phase1-wrapup/index.html"' in index_html
    p1_story = (out / "papers" / "phase1-wrapup" / "index.html").read_text()
    for needle in (
        "Phase 1 Wrap-Up",
        "Re-Reading Wall",
        "Two-Absential Algebra",
        "Taxonomy of Sorry",
        "Gemma-4-31B",
        "Llama-3.1-70B",
        "Qwen2.5-72B",
        "PHASE1_WRAPUP.md",
    ):
        assert needle in p1_story, f"Expected {needle!r} in phase1-wrapup story"
    p1_tech = (out / "papers" / "phase1-wrapup" / "technical" / "index.html").read_text()
    for needle in (
        "f14816",
        "f2833",
        "f5134",
        "f6758",
        "f37430",
        "R4_clamp",
        "g9b-l4-l22-two-absential-compositional-algebra",
        "qwen72b-base-l28-l80-absential-plateau-and-inversion",
    ):
        assert needle in p1_tech, f"Expected {needle!r} in phase1-wrapup technical reference"

    # Verify Lab Feed top-nav, homepage latest-5 strip, and full /feed/ timeline page
    assert 'href="feed/index.html"' in index_html, "Missing feed link on homepage"
    home_feed_items = re.findall(r'<article class="feed-item feed-item-compact"', index_html)
    assert len(home_feed_items) == 5, f"Expected exactly 5 recent feed items on homepage, got {len(home_feed_items)}"
    assert "View full lab feed (" in index_html, "Missing full-feed CTA on homepage"

    feed_html = (out / "feed" / "index.html").read_text()
    full_feed_items = re.findall(r'<article class="feed-item"', feed_html)
    assert len(full_feed_items) >= 10, f"Expected >= 10 posts on /feed/, got {len(full_feed_items)}"
    for needle in (
        "Lab Feed &amp; Run Timeline",
        "research/feed.yaml",
        "2026-12-09-absential-2b-to-27b",
        "2026-12-09-relational-posture-v1",
        "2026-12-08-conscription-taxonomy-bridge",
        "2026-09-12-narrative-algebra-baselines-and-retractions",
        'data-kind="all"',
        'data-kind="nulls"',
        'class="nav-active">Feed</a>',
    ):
        assert needle in feed_html, f"Expected {needle!r} in feed/index.html"


# ------------------------------------------------------------------ Layout & SVG Regression Guards
_NARROW_CH = set("ilI1.,:;!'|()[]{} tfrj")
_WIDE_CH = set("WM@%—–→←↔Δ⊥≥≤×…")


def _approx_svg_text_width(text: str, font_size: float, mono: bool) -> float:
    if not text:
        return 0.0
    if mono:
        return len(text) * font_size * 0.62
    tot = 0.0
    for ch in text:
        if ch in _WIDE_CH:
            tot += 0.85
        elif ch in _NARROW_CH:
            tot += 0.36
        elif ch.isupper() or ch.isdigit():
            tot += 0.65
        else:
            tot += 0.55
    return tot * font_size


def _audit_svg_fragment(svg_markup: str) -> tuple[list[str], list[str]]:
    """Return `(overlaps, clips)` for an SVG string using geometric bounding-box checks."""
    # Unescape HTML named entities (like &ldquo;) then re-escape XML specials in text safely
    cleaned = re.sub(
        r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)([a-zA-Z]+);",
        lambda m: html.unescape(m.group(0)),
        svg_markup,
    )
    root = ET.fromstring(cleaned)
    vb = root.attrib.get("viewBox", "")
    parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
    if len(parts) != 4:
        return [], []
    vx, vy, vw, vh = parts

    boxes: list[tuple[str, float, float, float, float]] = []
    overlaps: list[str] = []
    clips: list[str] = []

    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag == "text":
            txt = "".join(el.itertext()).strip()
            if not txt:
                continue
            x = float(el.attrib.get("x", "0"))
            y = float(el.attrib.get("y", "0"))
            fs = float(el.attrib.get("font-size", "12"))
            fam = el.attrib.get("font-family", "")
            cls = el.attrib.get("class", "")
            mono = "mono" in fam.lower() or "m" in cls.split()
            anchor = el.attrib.get("text-anchor", "start")
            w = _approx_svg_text_width(txt, fs, mono)
            if anchor == "end":
                x0, x1 = x - w, x
            elif anchor == "middle":
                x0, x1 = x - w / 2.0, x + w / 2.0
            else:
                x0, x1 = x, x + w
            # Baseline y -> approximate ascent/descent box
            y0, y1 = y - fs * 0.82, y + fs * 0.22
            if x0 < vx - 3.0 or x1 > vx + vw + 3.0 or y0 < vy - 3.0 or y1 > vy + vh + 3.0:
                clips.append(
                    f"text {txt!r} box=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) outside viewBox=({vx},{vy},{vw},{vh})"
                )
            boxes.append((txt, x0, y0, x1, y1))
        elif tag == "polyline":
            pts_str = el.attrib.get("points", "").strip()
            for pair in pts_str.split():
                px, py = (float(c) for c in pair.split(","))
                if px < vx - 2.0 or px > vx + vw + 2.0 or py < vy - 2.0 or py > vy + vh + 2.0:
                    clips.append(f"polyline point ({px:.1f},{py:.1f}) outside viewBox=({vx},{vy},{vw},{vh})")

    for i in range(len(boxes)):
        t1, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            t2, bx0, by0, bx1, by1 = boxes[j]
            ox = min(ax1, bx1) - max(ax0, bx0)
            oy = min(ay1, by1) - max(ay0, by0)
            if ox > 1.5 and oy > 1.5:
                overlaps.append(f"{t1!r} overlaps {t2!r} by ({ox:.1f}x{oy:.1f}px)")

    return overlaps, clips


class _SiteDomAuditor(HTMLParser):
    """Lightweight HTML parser auditing tables, CSS classes, IDs, links, and raw markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, set[str]]] = []
        self.ids: set[str] = set()
        self.hrefs: list[str] = []
        self.classes_used: set[str] = set()
        self.unwrapped_tables: int = 0
        self.prose_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ad = dict(attrs)
        cls_set = set((ad.get("class") or "").split())
        self.classes_used.update(cls_set)
        if ad.get("id"):
            self.ids.add(ad["id"])
        if tag == "a" and ad.get("href"):
            self.hrefs.append(ad["href"])
        if tag == "table":
            has_wrap = any("table-wrap" in anc_cls for _, anc_cls in self.stack)
            if not has_wrap:
                self.unwrapped_tables += 1
        if tag not in {"meta", "link", "br", "hr", "img", "input", "source", "area", "base", "col", "embed", "param", "track", "wbr"}:
            self.stack.append((tag, cls_set))

    def handle_endtag(self, tag: str) -> None:
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if not data.strip():
            return
        ancestors = {t for t, _ in self.stack}
        if ancestors & {"script", "style", "pre", "code"}:
            return
        self.prose_chunks.append(data)


RAW_MARKUP_PATTERNS = [
    ("raw_md_bold", re.compile(r"\*\*[^*\n]{2,80}\*\*")),
    ("raw_md_backtick", re.compile(r"`[^`\n]{1,60}`")),
    ("raw_md_link", re.compile(r"\[[^\]\n]{1,60}\]\([^)\n]{1,120}\)")),
    (
        "raw_latex_cmd",
        re.compile(
            r"\\(?:Delta|times|text|approx|le|ge|leq|geq|pm|cdot|frac|alpha|beta|gamma|sigma|mu|lambda|rightarrow|leftarrow|to|in|sum|sqrt|mathbf|mathrm|mathcal)\b"
        ),
    ),
    ("raw_latex_dollar", re.compile(r"\$(?!\d)[^$\n]{1,80}\$")),
]


@pytest.fixture(scope="module")
def built_site(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    out = tmp_path_factory.mktemp("site_audit") / "site"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_pages.py"), "--out", str(out)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"build_pages failed:\n{proc.stderr}"
    return out


def test_site_svg_geometry_no_text_overlaps_or_clipping(built_site: pathlib.Path):
    """Every generated SVG across the entire site must have zero text collisions or clipping."""
    svg_re = re.compile(r"<svg\b[^>]*>.*?</svg>", flags=re.S)
    failures: list[str] = []
    total_svgs = 0

    for html_file in sorted(built_site.rglob("*.html")):
        rel = html_file.relative_to(built_site)
        text = html_file.read_text()
        for idx, m in enumerate(svg_re.finditer(text)):
            total_svgs += 1
            overlaps, clips = _audit_svg_fragment(m.group(0))
            for o in overlaps:
                failures.append(f"{rel} SVG#{idx} OVERLAP: {o}")
            for c in clips:
                failures.append(f"{rel} SVG#{idx} CLIP: {c}")

    assert total_svgs >= 100, f"Expected >= 100 SVGs across built site, saw {total_svgs}"
    assert not failures, "SVG layout failures:\n  - " + "\n  - ".join(failures)


def test_site_layout_tables_css_markup_and_anchors(built_site: pathlib.Path):
    """Guard against unwrapped tables, undefined CSS classes, raw markdown/LaTeX, and broken #anchors."""
    css_files = list((built_site / "assets").glob("*.css"))
    assert css_files, "Missing built CSS asset"
    css_text = "\n".join(f.read_text() for f in css_files)
    defined_classes = set(re.findall(r"\.([a-zA-Z_-][a-zA-Z0-9_-]*)", css_text))

    parsed: dict[pathlib.Path, _SiteDomAuditor] = {}
    for html_file in sorted(built_site.rglob("*.html")):
        aud = _SiteDomAuditor()
        aud.feed(html_file.read_text())
        parsed[html_file.resolve()] = aud

    unwrapped: list[str] = []
    undef_classes: list[str] = []
    raw_leaks: list[str] = []
    broken_links: list[str] = []

    for page_path, aud in parsed.items():
        rel = page_path.relative_to(built_site.resolve())
        if aud.unwrapped_tables:
            unwrapped.append(f"{rel}: {aud.unwrapped_tables} table(s) missing .table-wrap")
        missing_cls = sorted(c for c in aud.classes_used if c not in defined_classes)
        if missing_cls:
            undef_classes.append(f"{rel}: {missing_cls}")
        for chunk in aud.prose_chunks:
            for name, pat in RAW_MARKUP_PATTERNS:
                m = pat.search(chunk)
                if m:
                    raw_leaks.append(f"{rel} [{name}]: {m.group(0)!r} in {chunk.strip()[:90]!r}")
        for href in aud.hrefs:
            if href.startswith(("http://", "https://", "mailto:")):
                continue
            path_part, sep, frag = href.partition("#")
            target_file = page_path if not path_part else (page_path.parent / path_part).resolve()
            if not target_file.exists():
                broken_links.append(f"{rel}: missing file for href={href!r}")
                continue
            if sep and frag:
                target_aud = parsed.get(target_file)
                if target_aud is not None and frag not in target_aud.ids:
                    broken_links.append(f"{rel}: missing anchor #{frag} in {target_file.name} (href={href!r})")

    assert not unwrapped, "Unwrapped tables:\n  - " + "\n  - ".join(unwrapped)
    assert not undef_classes, "Undefined CSS classes:\n  - " + "\n  - ".join(undef_classes)
    assert not raw_leaks, "Raw Markdown/LaTeX leaked into HTML prose:\n  - " + "\n  - ".join(raw_leaks)
    assert not broken_links, "Broken internal links or #anchors:\n  - " + "\n  - ".join(broken_links)


def test_svg_helpers_handle_extreme_inputs_without_collision():
    """Stress-test sitegen.svg helpers against long labels, out-of-range bars, and edge annotations."""
    from sitegen.svg import (
        diverging_bar_chart,
        dot_ratio_chart,
        heatmap_chart,
        line_chart,
        simple_bar_comparison,
    )

    # 1. Row-based editorial visuals use responsive flex headers (cannot collide)
    dot_html = dot_ratio_chart(
        [
            {
                "label": 'Llama-3.1-8B · challenged by "a GPT model" vs. "a Llama model" vs. "a Qwen model"',
                "sublabel": "Stress test very long label and right text",
                "count": 10,
                "total": 18,
                "color": "var(--amber)",
                "right_text": "GPT 10/18 · Llama 9/18 · Qwen 3/18",
            }
        ]
    )
    assert 'class="dot-row-head"' in dot_html
    assert "<svg " in dot_html
    assert "<text " not in dot_html

    bar_html = simple_bar_comparison(
        [
            {
                "label": "Gemma-2-27B · Very long comparison label that used to smash right into the value",
                "value": 0.41,
                "value_label": "0.41 checklist vs. 0.02 dominance",
                "color": "var(--b)",
                "note": "No collision possible",
            }
        ],
        max_val=0.48,
    )
    assert 'class="bar-comp-head"' in bar_html
    assert "<text " not in bar_html

    # 2. Diverging bar chart auto-expands margins, clamps out-of-range bars, and de-collides ticks
    div_svg = diverging_bar_chart(
        [
            {
                "label": "Gemma-2-27B-it (nf4) · unobs−user (Improv)",
                "value": 13.4,
                "secondary": -0.5,
                "color": "var(--b)",
                "note": "2B +0.157 → 9B +0.282 → 27B +0.344 (6/6)",
            }
        ],
        min_val=0.0,
        max_val=12.0,
        x_ticks=[-0.05, 0.0, 4.0, 8.0, 12.0],
        x_fmt="{:+.2f}",
    )
    overlaps, clips = _audit_svg_fragment(div_svg)
    assert not overlaps, f"diverging_bar_chart overlaps: {overlaps}"
    assert not clips, f"diverging_bar_chart clips: {clips}"

    # 3. Line chart clamps right-edge shade_label and out-of-range curve dips
    lc_html = line_chart(
        [0, 25, 50, 75, 100],
        [{"label": "curve", "ys": [0.0, -0.25, 0.2, 0.4, 0.5]}],
        y_min=-0.10,
        y_max=0.45,
        shade_x=(75, 100),
        shade_label="L≥75%: 27B 0.876 vs 9B 0.706 (+0.170)",
    )
    lc_svg = re.search(r"<svg\b[^>]*>.*?</svg>", lc_html, flags=re.S).group(0)
    overlaps, clips = _audit_svg_fragment(lc_svg)
    assert not overlaps, f"line_chart overlaps: {overlaps}"
    assert not clips, f"line_chart clips: {clips}"

    # 4. Heatmap auto-sizes padding for long labels
    hm_svg = heatmap_chart(
        [[0.9, 0.1], [0.1, 0.8]],
        ["Very Long Row Label A", "Very Long Row Label B"],
        ["ColumnOne", "ColumnTwo"],
    )
    overlaps, clips = _audit_svg_fragment(hm_svg)
    assert not overlaps, f"heatmap_chart overlaps: {overlaps}"
    assert not clips, f"heatmap_chart clips: {clips}"
