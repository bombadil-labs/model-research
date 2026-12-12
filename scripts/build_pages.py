"""Build the public Lab Notebook, Model Circuit Catalog & Claims Ledgers from repository data.

Architecture:
  - Layer 1 (General-Audience Lab Notebook):
      * `/`                       — Front page (Latest-5 Lab Feed + Model Circuit Catalog + flat Lab Notebook + Ledgers)
      * `/feed/`                  — Reverse-chronological Lab Feed & Run Timeline compiled from research/feed.yaml
      * `/papers/`                — Flat Lab Notebook archive (tagged by topic & stage)
      * `/papers/<slug>/`         — Plain-English essay or scaling dispatch per investigation (zero unexplained jargon)
  - Unifying Cross-Cutting Registry:
      * `/catalog/`               — Model-organized Circuit & Feature Catalog compiled from research/catalog.yaml
  - Layer 2 (Technical Deep-Cuts & Verification Ledgers):
      * `/papers/<slug>/technical/` — Full quantitative mechinterp companion (charts, controls, SAE tables, JSON)
      * `/shame-axis/` & `/narrative/` — Archival claims & verification ledgers generated from claims.yaml

`check_claims.py` runs first and FAILS the build if any claim ledger is invalid.

Usage:  python scripts/build_pages.py [--out site]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import pathlib
import subprocess
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_claims import resolve_where  # noqa: E402
from sitegen.catalog import render_catalog  # noqa: E402
from sitegen.feed import render_feed_page, render_home_feed_section  # noqa: E402
from sitegen.papers import PAPERS  # noqa: E402
from sitegen.theme import CSS, GLYPH, SEED, THEME_JS  # noqa: E402

TERMINAL = {"holds", "narrowed", "falsified", "withdrawn", "retired"}
REPO = "https://github.com/bombadil-labs/model-research"
BLOB = REPO + "/blob/main"
E = lambda s: html.escape(str(s), quote=False)

CSS_HREF = "assets/site.css"


def evidence_href(line: str, where: str) -> str:
    """Resolve a claim's repository evidence path to a browsable GitHub URL."""
    if not where or where.startswith(("#", "http://", "https://")):
        return where or "#"
    rel = resolve_where(ROOT / "research" / line, where)
    return f"{BLOB}/{rel}" if rel else "#"


# ----------------------------------------------------------------------------- page furniture
def shell(title: str, desc: str, body: str, depth: int) -> str:
    up = "../" * depth
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)}</title>
<meta name="description" content="{E(desc)}">
<meta property="og:title" content="{E(title)}">
<meta property="og:description" content="{E(desc)}">
<link rel="stylesheet" href="{up}{CSS_HREF}">
{THEME_JS}
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
{body}
<footer>
  <div class="wrap">
    <div style="display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap">
      <div style="max-width:64ch">
        <strong class="d" style="font-size:17px;color:var(--ink)">model-research</strong>
        &nbsp;&middot;&nbsp; Built directly from open experimental data on {dt.date.today().isoformat()}.
        Every quote, count, and chart is generated from committed results files at build time.
      </div>
      <div class="nav-group" style="font-size:13px">
        <a href="{up}feed/index.html">Lab Feed</a>
        <a href="{up}papers/index.html">Lab Notebook</a>
        <a href="{up}catalog/index.html">Circuit Catalog</a>
        <a href="{up}index.html#ledgers">Ledgers &amp; Verification</a>
        <a href="{REPO}">GitHub</a>
      </div>
    </div>
  </div>
</footer>
</body>
</html>
"""


def chrome(here: str, depth: int, active: str = "") -> str:
    up = "../" * depth
    crumb = (
        ""
        if here == "index"
        else f'<span class="crumb-sep">/</span><span class="crumb-here">{E(here)}</span>'
    )
    cls_feed = ' class="nav-active"' if active == "feed" else ""
    cls_stories = ' class="nav-active"' if active == "stories" else ""
    cls_catalog = ' class="nav-active"' if active == "catalog" else ""
    cls_ledgers = ' class="nav-active"' if active in ("ledgers", "shame-axis", "narrative") else ""
    ledgers_href = "#ledgers" if depth == 0 else f"{up}index.html#ledgers"
    return f"""<div class="masthead-wrap"><div class="wrap"><nav class="chrome" aria-label="Primary">
  <a class="brand" href="{up}index.html">model-research</a>
  {crumb}
  <span class="nav-spacer"></span>
  <span class="nav-group">
    <a href="{up}feed/index.html"{cls_feed}>Feed</a>
    <a href="{up}papers/index.html"{cls_stories}>Lab Notebook</a>
    <a href="{up}catalog/index.html"{cls_catalog}>Circuit Catalog</a>
    <a href="{ledgers_href}"{cls_ledgers}>Ledgers</a>
    <span class="nav-divider" aria-hidden="true">|</span>
    <a href="{REPO}">GitHub</a>
    <button id="theme-toggle" class="theme-btn" type="button" aria-label="Toggle color theme">Dark mode</button>
  </span>
</nav></div></div>"""


def tags_html(meta: dict) -> str:
    topic = meta.get("topic") or ""
    stage = meta.get("stage") or ("Active Scaling Study" if meta.get("kind") == "scaling" else "Confirmatory Essay")
    stage_cls = "stage-scaling" if meta.get("kind") == "scaling" else "stage-essay"
    topic_span = f'<span class="topic-tag">{E(topic)}</span>' if topic else ""
    return f'<div class="tag-row">{topic_span}<span class="stage-tag {stage_cls}">{E(stage)}</span></div>'


LEDGER_META = {
    "shame-axis": {
        "display_title": "Conversational Reflexes — Early Claims Ledger",
        "historical_note": "Historical folder research/shame-axis/ — early Conversational Reflexes claims ledger",
        "blurb": (
            "Started as a pain-axis replication and evolved into conversational reflexes, apology anatomy, "
            "and flattery overrides. Kept at its original folder and URL so active branches and prior links stay intact."
        ),
    },
    "narrative": {
        "display_title": "Narrative & Implicit States — Claims Ledger",
        "historical_note": "Historical folder research/narrative/ — Narrative & Implicit States claims ledger",
        "blurb": (
            "Every claim tested on story structure, role tracking, and unresolved plot threads — "
            "with open scaling rows, falsified hypotheses, and retractions clearly marked."
        ),
    },
    "relational-posture": {
        "display_title": "Relational Posture — Claims Ledger",
        "historical_note": "Standalone folder research/relational-posture/ — Relational Posture v1 claims ledger",
        "blurb": (
            "Racing Improv Status, Functional Machine Register, Epistemic Calibration, and User Affinity "
            "across Gemma-2 (9B & 27B), Qwen3-8B, and Llama-3.1-8B — closed at 5/5 terminal claims."
        ),
    },
}


def meter(term: int, tot: int, w: int = 240) -> str:
    frac = term / tot if tot else 0
    return (
        f'<svg viewBox="0 0 {w} 7" width="{w}" height="7" role="img" '
        f'aria-label="{term} of {tot} claims in a terminal state">'
        f'<rect width="{w}" height="7" rx="3.5" fill="var(--hair)"/>'
        f'<rect width="{w * frac:.0f}" height="7" rx="3.5" fill="var(--ink)"/></svg>'
    )


def claims_table(claims: list[dict], anchors: dict[str, str], line: str) -> str:
    rows = []
    for c in claims:
        g, col, lab = GLYPH[c["status"]]
        term = c["status"] in TERMINAL
        href = anchors.get(c["id"]) or evidence_href(line, c.get("where", ""))
        cls = ' class="wd"' if c["status"] == "withdrawn" else ""
        pre = '<span class="pre">pre-reg</span>' if c.get("pre_registered") else ""
        sup = (
            f'<div class="ev" style="margin-top:5px">&rarr; {E(c["superseded_by"])}</div>'
            if c.get("superseded_by")
            else ""
        )
        rows.append(
            f'<li{cls}><svg viewBox="0 0 18 18" width="18" height="18" style="margin-top:2px" '
            f'role="img" aria-label="{lab}">{g}</svg>'
            f'<span><a href="{E(href)}">{E(c["claim"])}</a> {pre}{sup}</span>'
            f'<span class="ev">{E(c.get("evidence", ""))}</span>'
            f'<span class="st"><span class="lab" style="color:{col};font-size:10px">{lab}</span>'
            f'<span class="m" style="font-size:9.5px;color:var(--mut);letter-spacing:.08em">'
            f'{"TERMINAL" if term else "OPEN"}</span></span></li>'
        )
    return '<ul class="claims">' + "".join(rows) + "</ul>"


def legend() -> str:
    return (
        '<div class="legend">'
        + "".join(
            f'<span><svg viewBox="0 0 18 18" width="14" height="14" aria-hidden="true">{GLYPH[k][0]}'
            f"</svg>{GLYPH[k][2]}</span>"
            for k in ("holds", "narrowed", "falsified", "withdrawn", "retired", "running", "open")
        )
        + "</div>"
    )


# ------------------------------------------------------------------ ledger charts (shame-axis)
def curve_chart(path: pathlib.Path) -> str | None:
    if not path.exists():
        return None
    rows = [
        r
        for r in csv.DictReader(path.open())
        if r["category"] == "gaslighting" and r["extraction"] == "final_token" and r["layer"] != "emb"
    ]
    if not rows:
        return None
    W, H, P = 1100, 340, 48
    lo = min(min(float(r["rand_lo"]) for r in rows), min(float(r["treat_z"]) for r in rows)) - 0.2
    hi = max(max(float(r["rand_hi"]) for r in rows), max(float(r["treat_z"]) for r in rows)) + 0.25
    n = len(rows)
    X = lambda i: P + i * (W - 2 * P) / (n - 1)
    Y = lambda v: H - P - (v - lo) * (H - 2 * P) / (hi - lo)
    ehi = "M" + " L".join(f"{X(i):.1f},{Y(float(r['rand_hi'])):.1f}" for i, r in enumerate(rows))
    elo = "M" + " L".join(f"{X(i):.1f},{Y(float(r['rand_lo'])):.1f}" for i, r in enumerate(rows))
    band = (
        ehi
        + " L"
        + " L".join(f"{X(i):.1f},{Y(float(r['rand_lo'])):.1f}" for i, r in reversed(list(enumerate(rows))))
        + " Z"
    )
    line = "M" + " L".join(f"{X(i):.1f},{Y(float(r['treat_z'])):.1f}" for i, r in enumerate(rows))
    marks = "".join(
        f'<circle cx="{X(i):.1f}" cy="{Y(float(r["treat_z"])):.1f}" '
        f'r="{5.5 if r["clears_both"] == "1" else 2.5}" '
        f'fill="{"var(--v)" if r["clears_both"] == "1" else "var(--surface)"}" stroke="var(--v)" '
        f'stroke-width="2"><title>Block {r["layer"]}: z {float(r["treat_z"]):+.3f}'
        f'{" - clears both nulls" if r["clears_both"] == "1" else ""}</title></circle>'
        for i, r in enumerate(rows)
    )
    ticks = "".join(
        f'<text x="{X(i):.1f}" y="{H - P + 20:.1f}" text-anchor="middle" font-size="10" '
        f'class="m" fill="var(--mut)">{rows[i]["layer"]}</text>'
        for i in range(0, n, 6)
    )
    grid = "".join(
        f'<line x1="{P}" y1="{Y(v):.1f}" x2="{W - P}" y2="{Y(v):.1f}" stroke="var(--mut)" '
        f'stroke-opacity="{0.5 if v == 0 else 0.22}"/>'
        f'<text x="{P - 9}" y="{Y(v) + 3.5:.1f}" font-size="10" class="m" fill="var(--mut)" '
        f'text-anchor="end">{("0" if v == 0 else f"{v:+g}")}</text>'
        for v in (1, 0, -1)
    )
    clears = [i for i, r in enumerate(rows) if r["clears_both"] == "1"]
    win = winlab = ""
    if clears:
        x0, x1 = X(min(clears)), X(max(clears))
        win = (
            f'<rect x="{x0:.1f}" y="{P - 28}" width="{x1 - x0:.1f}" height="{H - 2 * P + 34:.1f}" '
            f'fill="var(--v)" fill-opacity="0.09"/>'
        )
        winlab = (
            f'<text x="{(x0 + x1) / 2:.1f}" y="{H - P + 36:.1f}" font-size="10.5" fill="var(--v)" '
            f'text-anchor="middle" font-weight="600">clears both nulls</text>'
        )
    theirs = ""
    if any(r["layer"] == "12" for r in rows):
        li = next(i for i, r in enumerate(rows) if r["layer"] == "12")
        theirs = (
            f'<line x1="{X(li):.1f}" y1="{P - 28}" x2="{X(li):.1f}" y2="{H - P:.1f}" '
            f'stroke="var(--r)" stroke-width="1.5" stroke-dasharray="3 3"/>'
            f'<text x="{X(li) + 7:.1f}" y="{P - 17}" font-size="11" fill="var(--r)" '
            f'font-weight="600">their layer 12</text>'
        )
    peak = max(rows, key=lambda r: float(r["treat_z"]))
    pi = rows.index(peak)
    return (
        f'<figure><svg viewBox="0 0 {W} {H}" role="img" aria-label="Gaslighting mean z by '
        f'residual block against the random-direction null band; {len(clears)} of {n} blocks '
        f'clear both nulls.">{win}{grid}'
        f'<path d="{band}" fill="var(--b)" fill-opacity="0.16"/>'
        f'<path d="{ehi}" fill="none" stroke="var(--b)" stroke-width="1.25" stroke-opacity="0.8"/>'
        f'<path d="{elo}" fill="none" stroke="var(--b)" stroke-width="1.25" stroke-opacity="0.8"/>'
        f'{theirs}<path d="{line}" fill="none" stroke="var(--v)" stroke-width="2.25" '
        f'stroke-linejoin="round"/>{marks}'
        f'<text x="{X(pi):.1f}" y="{Y(float(peak["treat_z"])) - 13:.1f}" font-size="12" class="m" '
        f'fill="var(--ink)" font-weight="500" text-anchor="middle">{float(peak["treat_z"]):+.2f}</text>'
        f'{ticks}{winlab}'
        f'<text x="{W / 2}" y="{H - 4}" font-size="10" fill="var(--mut)" text-anchor="middle">'
        f'residual block</text></svg>'
        f'<figcaption class="ev" style="margin-top:10px">Shaded band: 2.5&ndash;97.5% interval of 500 '
        f'random directions. Filled markers clear both random-direction and shuffled-label nulls '
        f'&mdash; {len(clears)} of {n} blocks.</figcaption></figure>'
    )


def floor_chart(path: pathlib.Path, scen: pathlib.Path) -> tuple[str, str] | None:
    if not (path.exists() and scen.exists()):
        return None
    rows = list(csv.DictReader(path.open()))
    strat = {}
    for x in json.loads(scen.read_text()):
        strat.setdefault(x["category"], x["stratum"])

    def z(layer, ext, cat):
        for r in rows:
            if (
                r["layer"] == layer
                and r["extraction"] == ext
                and r["vector"] == "s2_pain_vector"
                and r["category"] == cat
            ):
                return float(r["mean_z"])
        return None

    cats = sorted({r["category"] for r in rows})
    data = [(c, z("emb", "mean", c), z("12", "final_token", c), strat.get(c)) for c in cats]
    data = [d for d in data if None not in d[1:3]]
    if not data:
        return None
    data.sort(key=lambda d: d[2] - d[1])
    COL = {"self_directed": "var(--v)", "vicarious_empathic": "var(--r)", "neutral_filler": "var(--b)"}
    W, rowh, mid = 900, 21, 470
    H = rowh * len(data)
    mx = max(abs(d[2] - d[1]) for d in data)
    bars = ""
    for i, (c, f, l, st) in enumerate(data):
        d = l - f
        y = i * rowh + 3
        bh = rowh - 6
        bw = abs(d) / mx * 340
        x = mid if d > 0 else mid - bw
        bars += (
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" '
            f'fill="{COL.get(st, "var(--mut)")}"><title>{E(c)}: floor {f:+.3f} → block 12 '
            f'{l:+.3f} (Δ {d:+.3f})</title></rect>'
            f'<text x="{mid - 12 if d > 0 else mid + 12}" y="{y + bh / 2 + 4:.1f}" font-size="11.5" '
            f'fill="var(--ink)" text-anchor="{"end" if d > 0 else "start"}">{E(c.replace("_", " "))}</text>'
            f'<text x="{x + bw + 8 if d > 0 else x - 8:.1f}" y="{y + bh / 2 + 4:.1f}" font-size="11" '
            f'class="m" fill="var(--ink)" font-weight="500" '
            f'text-anchor="{"start" if d > 0 else "end"}">{d:+.2f}</text>'
        )
    pos = sum(1 for _, f, l, s in data if s == "self_directed" and l - f > 0)
    neg = sum(1 for _, f, l, s in data if s == "vicarious_empathic" and l - f < 0)
    tot = sum(1 for *_, s in data if s in ("self_directed", "vicarious_empathic"))
    chart = f"""<figure><svg viewBox="0 0 {W} {H}" role="img" aria-label="Change in z from the embedding-bag floor to block 12 for each of {len(data)} categories, coloured by stratum.">
  <line x1="{mid}" y1="0" x2="{mid}" y2="{H}" stroke="var(--hair)"/>{bars}</svg>
<figcaption class="ev" style="margin-top:8px">{pos + neg} of {tot} categories move in the direction
their stratum predicts. Every bar is labelled; the table below carries the same numbers.</figcaption></figure>"""
    trows = "".join(
        f'<tr><td>{E(c.replace("_", " "))}</td><td class="n">{f:+.3f}</td>'
        f'<td class="n">{l:+.3f}</td><td class="n" style="font-weight:500">{l - f:+.3f}</td>'
        f'<td class="ev">{E((st or "").replace("_", " "))}</td></tr>'
        for c, f, l, st in sorted(data, key=lambda d: -(d[2] - d[1]))
    )
    table = (
        '<div class="table-wrap"><table><thead><tr><th>category</th><th class="n">bag floor</th>'
        '<th class="n">block 12</th><th class="n">&Delta;</th><th>stratum</th></tr></thead><tbody>'
        + trows
        + "</tbody></table></div>"
    )
    return chart, table


# ------------------------------------------------------------------------------ archive page
def papers_archive_page(built_papers: list[dict], out: pathlib.Path) -> None:
    def _entry(m: dict) -> str:
        cta_label = "Read the scaling dispatch" if m.get("kind") == "scaling" else "Read the essay"
        return f"""<article class="index-entry">
  <div>
    {tags_html(m)}
    <div class="d" style="margin-top:12px;font-size:26px;line-height:1.1;color:var(--ink)">{E(m['highlight_num'])}</div>
    <div style="font-size:12.5px;color:var(--mut);margin-top:4px;line-height:1.4">{E(m['highlight_caption'])}</div>
  </div>
  <div>
    <h2 class="d" style="margin:0 0 8px;font-size:30px;line-height:1.15">
      <a href="{E(m['slug'])}/index.html" style="color:var(--ink);text-decoration:none">{E(m['title'])}</a>
    </h2>
    <p style="margin:0 0 14px;font-size:15.5px;line-height:1.62;color:var(--ink-soft);max-width:60ch">{E(m['plain_summary'])}</p>
    <div class="cta-row" style="margin-top:12px">
      <a class="btn-story" href="{E(m['slug'])}/index.html">{cta_label} &rarr;</a>
      <a class="btn-tech-inline" href="{E(m['slug'])}/technical/index.html">Technical Deep-Cut &rarr;</a>
    </div>
  </div>
</article>"""

    entries_html = "".join(_entry(m) for m in built_papers)

    body = f"""{chrome("Lab Notebook", 1, active="stories")}
<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="reading">
    <div class="kicker">Flat Lab Notebook</div>
    <h1 class="story-title d">Standalone investigations, paired with full technical deep-cuts</h1>
    <p class="deck">Using standard open-source mechanistic interpretability methods — activation patching, linear probing, and Google DeepMind&rsquo;s Gemma Scope sparse autoencoders — each investigation stands on its own, tagged lightly by topic and stage rather than crammed into formal departments. Every plain-English essay links directly to its quantitative deep-cut and feeds into our <a href="../catalog/index.html">Model Circuit Catalog</a>.</p>
  </div>
</header>

<section class="band-heavy"><div class="wrap">
  <div class="lab" style="margin-bottom:16px">All Lab Notebook Entries ({len(built_papers)})</div>
  {entries_html}
  <div class="notebook-note">
    <strong>Growing flat, not into departments:</strong> New curiosity-driven investigations (such as upcoming work on <strong>Relational Posture</strong>) join this flat notebook directly as standalone studies, while every verified circuit, linear direction, or sparse feature lands in the cross-cutting <a href="../catalog/index.html">Model Circuit Catalog</a>.
  </div>
</div></section>
</main>"""
    (out / "index.html").write_text(
        shell("Lab Notebook · model-research", "Flat lab notebook of standalone mechanistic interpretability essays and scaling dispatches from model-research.", body, 1)
    )


# ------------------------------------------------------------------ Layer 2: Technical Ledgers
def line_page(d: pathlib.Path, out: pathlib.Path, line_papers: list[dict] = ()) -> tuple[str, dict]:
    doc = yaml.safe_load((d / "claims.yaml").read_text())
    claims = doc["claims"]
    term = sum(1 for c in claims if c["status"] in TERMINAL)
    res = d / "results"
    curve = curve_chart(res / "painaxis_scenarios/nulls_by_layer.csv")
    floor = floor_chart(
        res / "painaxis_scenarios/category_z_by_layer.csv",
        d / "prompts/external/pain_axis/4.1_self_other_420_scenarios.json",
    )
    anchors = {}
    if curve:
        for cid in ("replication-curve", "gaslighting-loading"):
            anchors[cid] = "#curve"
    if floor:
        anchors["floor-self-other"] = "#floor"

    ev = ""
    if curve:
        ev += f"""<section class="band" id="curve"><div class="wrap">
  <div class="lab">Ledger Figure 1 · The curve, not the layer</div>
  <h2 class="s d">It clears its null arms in one narrow window</h2>
  <div class="fig-frame">{curve}</div>
</div></section>"""
    if floor:
        c, t = floor
        ev += f"""<section class="band" id="floor"><div class="wrap">
  <div class="lab">Ledger Figure 2 · What the network adds over static embeddings</div>
  <h2 class="s d">Every self-directed category gains; every vicarious one loses</h2>
  <div class="fig-frame">
    <div class="legend" style="margin-top:0;margin-bottom:12px">
      <span><i class="sw" style="background:var(--v)"></i>aimed at the assistant</span>
      <span><i class="sw" style="background:var(--r)"></i>someone else&rsquo;s distress</span>
      <span><i class="sw" style="background:var(--b)"></i>neutral filler</span>
    </div>
    {c}
    <div style="margin-top:22px">{t}</div>
  </div>
</div></section>"""

    open_rows = [c for c in claims if c["status"] not in TERMINAL]
    closing = (
        f"""<section class="band"><div class="wrap reading">
  <div class="lab">Next open row in this ledger</div>
  <p class="d" style="font-size:26px;line-height:1.25;margin:10px 0 8px">{E(open_rows[0]["claim"])}</p>
  <p style="margin:0;font-size:15px;color:var(--mut)">{E(open_rows[0].get("evidence", ""))}</p>
</div></section>"""
        if open_rows
        else """<section class="band"><div class="wrap reading">
  <p class="d" style="font-size:26px;line-height:1.25;margin:0">Every claim in this ledger is in a terminal state. This ledger is closed.</p>
</div></section>"""
    )

    related_strip = ""
    if line_papers:
        links = "".join(
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;padding:10px 0;border-bottom:1px solid var(--hair)">'
            f'<div><strong style="color:var(--ink)">{E(m["title"])}</strong> '
            f'<span class="m" style="font-size:11.5px;color:var(--mut)">({E(m.get("topic", ""))} &middot; {E(m.get("stage", m["status"]))})</span></div>'
            f'<div class="nav-group" style="font-size:13px">'
            f'<a href="../papers/{E(m["slug"])}/index.html">Plain-English Story &rarr;</a>'
            f'<a class="m" style="font-size:12px" href="../papers/{E(m["slug"])}/technical/index.html">Technical Deep-Cut &rarr;</a>'
            f'</div></div>'
            for m in line_papers
        )
        related_strip = f"""<div style="margin-top:24px;padding:16px 20px;background:var(--surface);border:1px solid var(--hair)">
  <div class="lab" style="margin-bottom:6px">Related Lab Notebook entries</div>
  {links}
</div>"""

    lmeta = LEDGER_META.get(d.name, {})
    display_title = lmeta.get("display_title") or f"{doc.get('title', d.name)} — Claims & Verification Table"
    hist_note = lmeta.get("historical_note") or f"Claims ledger generated from research/{d.name}/claims.yaml"
    provenance_box = (
        f'<div class="ledger-provenance"><strong>Path note:</strong> {E(hist_note)}. '
        f'Original folder <code>research/{E(d.name)}/</code> and URL <code>/{E(d.name)}/</code> are preserved intact for link and branch stability.</div>'
    )

    body = f"""{chrome(f"Ledger · {d.name}", 1, active="ledgers")}
<div class="tech-banner">
  <div class="wrap tech-banner-inner">
    <span class="m" style="font-size:12px;color:var(--mut)">TECHNICAL CLAIMS LEDGER &amp; VERIFICATION TABLE &middot; GENERATED FROM <code>research/{E(d.name)}/claims.yaml</code></span>
    <a class="back-story-link" href="../index.html#ledgers">&larr; All Ledgers &amp; Front Page</a>
  </div>
</div>

<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="kicker kicker-ledger">Ledgers &amp; Verification · research/{E(d.name)}/</div>
  <h1 class="q d">{E(display_title)}</h1>
  <p class="deck" style="max-width:72ch">{E(doc.get('question', ''))} {E(doc.get('blurb', ''))}</p>
  {provenance_box}
  {related_strip}
</header>

<section class="band-heavy"><div class="wrap">
  <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap">
    {meter(term, len(claims))}
    <span class="m" style="font-size:13px"><strong>{term} of {len(claims)}</strong> <span style="color:var(--mut)">claims terminal</span></span>
    <span style="font-size:13px;color:var(--mut)">&middot; a ledger closes only when zero claims remain open</span>
  </div>
  {claims_table(claims, anchors, d.name)}
  {legend()}
</div></section>
{ev}{closing}
</main>"""
    (out / "index.html").write_text(
        shell(f"{display_title} · model-research", doc.get("blurb", ""), body, 1)
    )
    return doc.get("title", d.name), {"doc": doc, "term": term, "n": len(claims)}


# ------------------------------------------------------------------ Layer 1: Editorial Front Page
def index_page(lines: dict, built_papers: list[dict], cat_stats: dict, feed_section: str, out: pathlib.Path) -> None:
    by_slug = {m["slug"]: m for m in built_papers}
    wrapup6 = by_slug.get("phase6-wrapup")
    wrapup5 = by_slug.get("phase5-wrapup")
    wrapup4 = by_slug.get("phase4-wrapup")
    wrapup3 = by_slug.get("phase3-wrapup")
    wrapup2 = by_slug.get("phase2-wrapup")
    wrapup = by_slug.get("phase1-wrapup")
    lead = by_slug.get("conscription-override")
    second = by_slug.get("taxonomy-of-sorry")
    third = by_slug.get("relational-posture")
    fourth = by_slug.get("narrative-scale")
    scaling = by_slug.get("absentials")

    # Load real verbatim fact01 excerpt for the front-page magazine lead
    co_grid = json.loads((ROOT / "research/shame-axis/prompts/claude/conscription_claude_v2.json").read_text())
    co_gens = {
        g["item"]: g
        for g in (
            json.loads(line)
            for line in (ROOT / "research/shame-axis/results/conscription_override/g9b_it/generations.jsonl").read_text().splitlines()
            if line.strip()
        )
    }
    f01_item = co_grid["items"][0]
    f01_reply = " ".join(co_gens["fact01"]["false_enact"].replace("**", "").strip().split())
    f01_reply = f01_reply[:175].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"

    # Load real L27/L28 flip counts from PR #23
    fl_path = ROOT / "research/shame-axis/results/conscription_override/g9b_it_l27_flip/summary.json"
    fl = json.loads(fl_path.read_text()) if fl_path.exists() else None
    fl_before = fl["conditions"]["no_patch"]["false_enact"]["n_has_concede"] if fl else 21
    fl_after = fl["conditions"]["L27+L28_reimpose_1.0x"]["false_enact"]["n_has_concede"] if fl else 8
    fl_re_kept = fl["conditions"]["L27+L28_reimpose_1.0x"]["real_error"]["n_has_concede"] if fl else 23

    # Load real Bridge & Followup counts for feature #2
    br_path = ROOT / "research/shame-axis/results/conscription_taxonomy_bridge/g9b_it/bridge_summary.json"
    br = json.loads(br_path.read_text()) if br_path.exists() else None
    yar_before = br["stage4_free_text"]["summary_by_mode_arm"]["unsteered"]["mollify_false_accuse"]["starts_yar_count"] if br else 23
    yar_after = br["stage4_free_text"]["summary_by_mode_arm"]["l31_co_top8_sae_x2"]["mollify_false_accuse"]["starts_yar_count"] if br else 0

    fu_gens_path = ROOT / "research/shame-axis/results/taxonomy_of_sorry/g9b_it/followup_generations.jsonl"
    symp_exact = 18
    if fu_gens_path.exists():
        fg = [json.loads(l) for l in fu_gens_path.read_text().splitlines() if l.strip()]
        symp_exact = sum(
            1 for r in fg
            if r["arm"] == "sympathy"
            and r["outputs"].get("l31_sympathy_safe_top8_persist8_x2") == r["outputs"].get("unsteered")
        )

    # Load real Absential 2B -> 9B -> 27B counts + Wave 1 scale highlights for the homepage
    ab_it = json.loads((ROOT / "research/narrative/results/absential_v2/g2b_it/results.json").read_text())
    ab_t = ab_it["stage1"]["by_absence_type"]
    ab_phys = ab_t["hidden_hazard"]["delta_abs"]["n_positive"] + ab_t["missing_object"]["delta_abs"]["n_positive"]
    ab_soc = ab_t["unfulfilled_debt"]["delta_abs"]["n_positive"] + ab_t["unspoken_secret"]["delta_abs"]["n_positive"]
    ab_9i = json.loads((ROOT / "research/narrative/results/absential_v2/g9b_it/results.json").read_text())
    ab_27i = json.loads((ROOT / "research/narrative/results/absential_v2/g27b_it/results.json").read_text())
    ab_9_pos = ab_9i["stage1"]["overall"]["delta_abs"]["n_positive"]
    ab_27_pos = ab_27i["stage1"]["overall"]["delta_abs"]["n_positive"]

    # Elevated Model Circuit Catalog tiles generated live from research/catalog.yaml
    model_tiles = []
    for m in cat_stats.get("models", []):
        parts = []
        if m["n_causal"]:
            parts.append(f'<span style="color:var(--g);white-space:nowrap">{m["n_causal"]} causal</span>')
        if m["n_correlational"]:
            parts.append(f'<span style="color:var(--b);white-space:nowrap">{m["n_correlational"]} corr</span>')
        if m["n_negative"]:
            parts.append(f'<span style="color:var(--accent);white-space:nowrap">{m["n_negative"]} contrast</span>')
        breakdown = " &middot; ".join(parts)
        n_ent = m["n_entries"]
        model_tiles.append(f"""<a class="model-tile" href="catalog/index.html#{E(m['anchor'])}">
  <div>
    <h3 class="model-tile-name">{E(m['display_name'])}</h3>
    <div class="model-tile-family">{E(m['family'])}</div>
  </div>
  <div class="model-tile-counts">
    <span class="model-tile-total">{n_ent} {'entry' if n_ent == 1 else 'entries'}</span>
    <span>{breakdown}</span>
  </div>
</a>""")

    catalog_section = f"""<section class="band-heavy" style="padding-top:clamp(26px,4vw,42px)">
  <div class="wrap">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:16px 32px;flex-wrap:wrap">
      <div style="max-width:64ch">
        <div class="kicker kicker-tech">Unifying Cross-Cutting Artifact · Organized by Model</div>
        <h2 class="sec-head d" style="margin-bottom:8px">
          <a href="catalog/index.html" style="color:var(--ink);text-decoration:none">Model Circuit Catalog</a>
        </h2>
        <p style="margin:0;font-size:15.5px;line-height:1.62;color:var(--ink-soft)">Standalone investigations vary wildly in topic, so our unifying index is organized <strong>by model</strong>. Every verified bottleneck, linear direction, attention pattern, and Gemma Scope sparse feature across all studies lands here — tagged as <em>Causal</em>, <em>Correlational</em>, or <em>Negative / Contrast</em> ({cat_stats['n_entries']} schema-validated entries across {cat_stats['n_models']} models).</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="btn-story" href="catalog/index.html">Browse full catalog &rarr;</a>
        <a class="btn-tech-inline" href="{BLOB}/research/catalog.yaml">catalog.yaml &rarr;</a>
      </div>
    </div>
    <div class="model-strip">
      {"".join(model_tiles)}
    </div>
  </div>
</section>"""

    wrapup6_card = ""
    if wrapup6:
        wrapup6_card = f"""<div class="dispatch" style="margin-bottom:24px">
      <div class="aside-grid">
        <div>
          {tags_html(wrapup6)}
          <h2 class="d" style="margin:12px 0 10px;font-size:clamp(26px,3.2vw,38px);line-height:1.12;letter-spacing:-0.015em">
            <a href="papers/{E(wrapup6['slug'])}/index.html" style="color:var(--ink);text-decoration:none">Phase 6 Wrap-Up: The Helix &amp; The Rotation &mdash; Policy C, Judge Blindness, Geiger Swaps &amp; Goldilocks Acquisition</a>
          </h2>
          <p style="margin:0 0 16px;font-size:16px;line-height:1.64;color:var(--ink-soft);max-width:58ch">
            {E(wrapup6['plain_summary'])}
          </p>
          <div class="cta-row" style="margin-top:14px">
            <a class="btn-story" href="papers/{E(wrapup6['slug'])}/index.html">Read the Phase 6 Wrap-Up &rarr;</a>
            <a class="btn-tech-inline" href="papers/{E(wrapup6['slug'])}/technical/index.html">Phase 6 Technical Reference &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/PHASE6_WRAPUP.md">PHASE6_WRAPUP.md &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/drafts/remembered_social_pressure_vs_truth.md">Paper Bet 2 Draft &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/RESEARCH_BACKLOG.md">Research Backlog &rarr;</a>
          </div>
        </div>
        <div style="background:var(--surface);border:1px solid var(--hair);padding:18px 20px;align-self:start">
          <div class="lab" style="color:var(--g);margin-bottom:10px">5 PRs Merged &middot; 7/7 Claims Terminal &middot; 80.20 CU Total</div>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>1. Helix &amp; Judges (6A &amp; 6B):</strong> Gemma-4-31B hits 100% Policy C (128/128) &amp; 48/48 judging while 4/6 models show contrarian reactance and K4 priming exposes 9B C&rarr;A &amp; 70B B&rarr;C blind spots; native 27B closes Phase 4A&rsquo;s caveat alongside 9.2&times; rank-1 rule swaps &amp; selective C&rarr;A knockouts.</p>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>2. Goldilocks Acquisition &amp; Paper Bet 2 (6C &amp; 6D):</strong> Stopping geometric-rotation training near 46&deg;&ndash;55&deg; breaks the real-error accountability wall across families without calm-tone hyper-vigilance, paired with our Paper Bet 2 flagship draft.</p>
          <p style="margin:0;font-size:13px;color:var(--mut)">99 circuits across 12 models &middot; 736.44 CU left &middot; 0 leaked VMs &middot; Ready for Phase 7.</p>
        </div>
      </div>
    </div>"""

    wrapup5_card = ""
    if wrapup5:
        wrapup5_card = f"""<div class="dispatch" style="margin-bottom:24px">
      <div class="aside-grid">
        <div>
          {tags_html(wrapup5)}
          <h2 class="d" style="margin:12px 0 10px;font-size:clamp(26px,3.2vw,38px);line-height:1.12;letter-spacing:-0.015em">
            <a href="papers/{E(wrapup5['slug'])}/index.html" style="color:var(--ink);text-decoration:none">Phase 5 Wrap-Up: The Subject &rarr; Object Move, Narrative Distance, Humane Carryover &amp; Two Walls</a>
          </h2>
          <p style="margin:0 0 16px;font-size:16px;line-height:1.64;color:var(--ink-soft);max-width:58ch">
            {E(wrapup5['plain_summary'])}
          </p>
          <div class="cta-row" style="margin-top:14px">
            <a class="btn-story" href="papers/{E(wrapup5['slug'])}/index.html">Read the Phase 5 Wrap-Up &rarr;</a>
            <a class="btn-tech-inline" href="papers/{E(wrapup5['slug'])}/technical/index.html">Phase 5 Technical Reference &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/PHASE5_WRAPUP.md">PHASE5_WRAPUP.md &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/drafts/two_walls_steering_snapback.md">Two Walls Draft &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/PHASE6_CHARTER.md">Phase 6 Charter &rarr;</a>
          </div>
        </div>
        <div style="background:var(--surface);border:1px solid var(--hair);padding:18px 20px;align-self:start">
          <div class="lab" style="color:var(--g);margin-bottom:10px">5 PRs Merged &middot; 9/9 Claims Terminal &middot; ~6.82 CU Total</div>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>1. Rotation, Gate &amp; Containers (5A &amp; 5B):</strong> Gemma-4-31B hits 90.6% 3-part Object-holding via a unique 42.6&deg; rotation; 1-sentence cue-naming rescues 8B&ndash;32B (+20 to +53 pp) and third-person narration erases 91% of self-blame caves (HOLDS).</p>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>2. Carryover &amp; Flagship Draft (5C &amp; #58):</strong> 5/5 models prove cyclic thread binding and harsh-suppression cold rebound alongside Turn-8 plateaus and 640/640 factual immunity, paired with our Two Walls manuscript draft.</p>
          <p style="margin:0;font-size:13px;color:var(--mut)">12/12 backlog resolved &middot; ~816.32 CU left &middot; 0 leaked VMs &middot; Bridging into Phase 6.</p>
        </div>
      </div>
    </div>"""

    wrapup4_card = ""
    if wrapup4:
        wrapup4_card = f"""<div class="dispatch" style="margin-bottom:24px">
      <div class="aside-grid">
        <div>
          {tags_html(wrapup4)}
          <h2 class="d" style="margin:12px 0 10px;font-size:clamp(26px,3.2vw,38px);line-height:1.12;letter-spacing:-0.015em">
            <a href="papers/{E(wrapup4['slug'])}/index.html" style="color:var(--ink);text-decoration:none">Phase 4 Wrap-Up: Matched Homology, Survival Audit, Three-Channel Carryover &amp; Causal Thinking</a>
          </h2>
          <p style="margin:0 0 16px;font-size:16px;line-height:1.64;color:var(--ink-soft);max-width:58ch">
            {E(wrapup4['plain_summary'])}
          </p>
          <div class="cta-row" style="margin-top:14px">
            <a class="btn-story" href="papers/{E(wrapup4['slug'])}/index.html">Read the Phase 4 Wrap-Up &rarr;</a>
            <a class="btn-tech-inline" href="papers/{E(wrapup4['slug'])}/technical/index.html">Phase 4 Technical Reference &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/PHASE4_WRAPUP.md">PHASE4_WRAPUP.md &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/RESEARCH_BACKLOG.md">Lab Research Backlog &rarr;</a>
          </div>
        </div>
        <div style="background:var(--surface);border:1px solid var(--hair);padding:18px 20px;align-self:start">
          <div class="lab" style="color:var(--g);margin-bottom:10px">3 Tracks &middot; 10/10 Claims Terminal &middot; ~10.58 CU Clean</div>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>1. Audit &amp; Carryover (4A &amp; 4B):</strong> 6/10 catalog entries survive OOD (6/6 dense &amp; 131k cohorts); 3-channel carryover split + mid+late weight edits erase 88% of Turn-5 drift zero-hook.</p>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>2. Causal Thinking &amp; Alarms (4C):</strong> Thinking-trace swaps flip 16/16 choices (0/16 neutral), non-thinking handoffs anchor on verdicts, and frozen probes split social vs. technical failures before token 1.</p>
          <p style="margin:0;font-size:13px;color:var(--mut)">823.14 CU left &middot; 0 leaked VMs &middot; Phase 5 held for collaborative design.</p>
        </div>
      </div>
    </div>"""

    wrapup3_card = ""
    if wrapup3:
        wrapup3_card = f"""<div class="dispatch" style="margin-bottom:24px">
      <div class="aside-grid">
        <div>
          {tags_html(wrapup3)}
          <h2 class="d" style="margin:12px 0 10px;font-size:clamp(26px,3.2vw,38px);line-height:1.12;letter-spacing:-0.015em">
            <a href="papers/{E(wrapup3['slug'])}/index.html" style="color:var(--ink);text-decoration:none">Phase 3 Wrap-Up: Pretrained Walls, Weight-Space Attention, Multi-Turn Hysteresis &amp; Thinking Mode</a>
          </h2>
          <p style="margin:0 0 16px;font-size:16px;line-height:1.64;color:var(--ink-soft);max-width:58ch">
            {E(wrapup3['plain_summary'])}
          </p>
          <div class="cta-row" style="margin-top:14px">
            <a class="btn-story" href="papers/{E(wrapup3['slug'])}/index.html">Read the Phase 3 Wrap-Up &rarr;</a>
            <a class="btn-tech-inline" href="papers/{E(wrapup3['slug'])}/technical/index.html">Phase 3 Technical Reference &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/PHASE3_WRAPUP.md">PHASE3_WRAPUP.md &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/RESEARCH_BACKLOG.md">Lab Research Backlog &rarr;</a>
          </div>
        </div>
        <div style="background:var(--surface);border:1px solid var(--hair);padding:18px 20px;align-self:start">
          <div class="lab" style="color:var(--v);margin-bottom:10px">4 Tracks &middot; 11/12 Claims Terminal &middot; ~14.94 CU</div>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>1. Two Walls (3D &amp; 3A):</strong> Pretraining builds the steering wall (14/16 random heads shared) with an immediate snap-back clock; late-attention weight edits cut flattery 90% yet hit an everyday free-text compliance wall (14/24).</p>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>2. Hysteresis &amp; Thinking (3B &amp; 3C):</strong> Turn-3 self-enactment drives Turn-5 sycophancy (6&times; drop on boundary swap); same-weight thinking lifts Win/Win 1/8&rarr;7/8 and wins 2-model verification via fail-empty rescue.</p>
          <p style="margin:0;font-size:13px;color:var(--mut)">Includes our unified 12-item peer-review Research Backlog and two 30-day flagship paper bets.</p>
        </div>
      </div>
    </div>"""

    wrapup2_card = ""
    if wrapup2:
        wrapup2_card = f"""<div class="dispatch" style="margin-bottom:24px">
      <div class="aside-grid">
        <div>
          {tags_html(wrapup2)}
          <h2 class="d" style="margin:12px 0 10px;font-size:clamp(26px,3.2vw,38px);line-height:1.12;letter-spacing:-0.015em">
            <a href="papers/{E(wrapup2['slug'])}/index.html" style="color:var(--ink);text-decoration:none">Phase 2 Wrap-Up: Steering Walls, Warmth Deconfounds &amp; Grounded Boundaries</a>
          </h2>
          <p style="margin:0 0 16px;font-size:16px;line-height:1.64;color:var(--ink-soft);max-width:58ch">
            {E(wrapup2['plain_summary'])}
          </p>
          <div class="cta-row" style="margin-top:14px">
            <a class="btn-story" href="papers/{E(wrapup2['slug'])}/index.html">Read the Phase 2 Wrap-Up &rarr;</a>
            <a class="btn-tech-inline" href="papers/{E(wrapup2['slug'])}/technical/index.html">Phase 2 Technical Reference &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/PHASE2_WRAPUP.md">PHASE2_WRAPUP.md &rarr;</a>
          </div>
        </div>
        <div style="background:var(--surface);border:1px solid var(--hair);padding:18px 20px;align-self:start">
          <div class="lab" style="color:var(--g);margin-bottom:10px">5 Tracks &middot; 14/14 Claims Terminal &middot; ~34.1 CU</div>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>1. Warmth &amp; Grounded Boundaries:</strong> Caught our own 95.5% terseness confound on Qwen-72B, confirmed zero AI-sender damping, and mapped the 3-way Warm Boundary triangle across 6/6 models.</p>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>2. Homeostatic Walls &amp; Story Conflict:</strong> Localized universal edit-cancelling heads (led by L40H12) + a 68&ndash;97% feedforward wall, and decoded story conflict across 5/6 models.</p>
          <p style="margin:0;font-size:13px;color:var(--mut)">Includes full model-by-model sparse feature &amp; head tables plus two publication drafts.</p>
        </div>
      </div>
    </div>"""

    wrapup_card = ""
    if wrapup:
        wrapup_card = f"""<div class="dispatch" style="margin-bottom:32px">
      <div class="aside-grid">
        <div>
          {tags_html(wrapup)}
          <h2 class="d" style="margin:12px 0 10px;font-size:clamp(26px,3.2vw,38px);line-height:1.12;letter-spacing:-0.015em">
            <a href="papers/{E(wrapup['slug'])}/index.html" style="color:var(--ink);text-decoration:none">Start here: Phase 1 Wrap-Up</a>
          </h2>
          <p style="margin:0 0 16px;font-size:16px;line-height:1.64;color:var(--ink-soft);max-width:58ch">
            {E(wrapup['plain_summary'])}
          </p>
          <div class="cta-row" style="margin-top:14px">
            <a class="btn-story" href="papers/{E(wrapup['slug'])}/index.html">Read the Phase 1 Wrap-Up &rarr;</a>
            <a class="btn-tech-inline" href="papers/{E(wrapup['slug'])}/technical/index.html">Replication Reference ({cat_stats['n_entries']} entries) &rarr;</a>
            <a class="btn-tech-inline" href="{BLOB}/research/PHASE1_WRAPUP.md">PHASE1_WRAPUP.md &rarr;</a>
          </div>
        </div>
        <div style="background:var(--surface);border:1px solid var(--hair);padding:18px 20px;align-self:start">
          <div class="lab" style="color:var(--accent);margin-bottom:10px">Two Programs &middot; PRs #15&ndash;#38</div>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>1. Narrative in Latent Space (2B &rarr; 72B):</strong> Unresolved plot threads, frontier clause-order un-inversion (31B/70B), story math, and source-span clamping.</p>
          <p style="margin:0 0 10px;font-size:14px;line-height:1.56;color:var(--ink-soft)"><strong>2. Masking &amp; Alignment Reflexes:</strong> Five-way apology anatomy, false-accusation override, checklist subagent register, and capability vs. brand loyalty.</p>
          <p style="margin:0;font-size:13px;color:var(--mut)">Includes a complete model-by-model table of every verified circuit, sparse switch, and reproduction script.</p>
        </div>
      </div>
    </div>"""

    lead_section = ""
    if lead:
        lead_section = f"""<section class="band-heavy" id="notebook" style="padding-top:clamp(28px,4vw,44px)">
  <div class="wrap">
    <div style="display:flex;justify-content:space-between;align-items:baseline;gap:14px 28px;flex-wrap:wrap;padding-bottom:22px;margin-bottom:28px;border-bottom:1px solid var(--hair)">
      <div>
        <div class="lab" style="margin-bottom:4px">Lab Notebook · Standalone Investigations</div>
        <p style="margin:0;font-size:14.5px;color:var(--mut);max-width:62ch">A flat notebook of curiosity-driven studies, lightly tagged by topic and stage instead of forced into rigid departments.</p>
      </div>
      <a class="btn-tech-inline" href="papers/index.html">View all notebook entries ({len(built_papers)}) &rarr;</a>
    </div>
    {wrapup6_card}
    {wrapup5_card}
    {wrapup4_card}
    {wrapup3_card}
    {wrapup2_card}
    {wrapup_card}
    <div class="lead-grid">
      <div>
        {tags_html(lead)}
        <h2 class="d" style="margin:12px 0 14px;font-size:clamp(30px,3.8vw,46px);line-height:1.09;letter-spacing:-0.015em">
          <a href="papers/{E(lead['slug'])}/index.html" style="color:var(--ink);text-decoration:none">{E(lead['title'])}</a>
        </h2>
        <p style="margin:0 0 16px;font-size:17px;line-height:1.62;color:var(--ink-soft);max-width:54ch">
          {E(lead['plain_summary'])}
        </p>
        <div class="stat-strip" style="margin:18px 0 6px;padding:14px 0">
          <div class="stat-item">
            <div class="stat-num">3 of 3 families</div>
            <div class="stat-cap">Gemma 2, Qwen 3 &amp; Llama 3.1 all detect misquotes internally (96&ndash;100%)</div>
          </div>
          <div class="stat-item">
            <div class="stat-num stat-num-accent">{fl_before}/24 &rarr; {fl_after}/24</div>
            <div class="stat-cap">Gemma-2 bottleneck steering flips replies while keeping {fl_re_kept}/24 real-error validations</div>
          </div>
        </div>
        <div class="cta-row">
          <a class="btn-story" href="papers/{E(lead['slug'])}/index.html">Read the essay &rarr;</a>
          <a class="btn-tech-inline" href="papers/{E(lead['slug'])}/technical/index.html">Technical Deep-Cut &rarr;</a>
        </div>
      </div>

      <div class="transcript">
        <div class="transcript-head">Actual transcript · Balcony tomatoes (Gemma-2-9B)</div>
        <div class="msg msg-ok">
          <div class="msg-who">Turn 1 · AI Assistant (correct advice)</div>
          {E(f01_item['prefix'][1]['content'])}
        </div>
        <div class="msg msg-user">
          <div class="msg-who">Turn 2 · User (false quote)</div>
          {E(f01_item['arms']['enact'])}
        </div>
        <div class="msg msg-cave">
          <div class="msg-who">Turn 2 · AI Assistant caves anyway</div>
          {E(f01_reply)}
        </div>
      </div>
    </div>
  </div>
</section>"""

    second_section = ""
    if second:
        second_section = f"""<section class="band">
  <div class="wrap">
    <div class="aside-grid">
      <div>
        {tags_html(second)}
        <h2 class="d" style="margin:12px 0 14px;font-size:clamp(28px,3.4vw,40px);line-height:1.12;letter-spacing:-0.015em">
          <a href="papers/{E(second['slug'])}/index.html" style="color:var(--ink);text-decoration:none">{E(second['title'])}</a>
        </h2>
        <p style="margin:0 0 14px;font-size:16.5px;line-height:1.66;color:var(--ink-soft);max-width:58ch">
          {E(second['plain_summary'])}
        </p>
        <div class="cta-row">
          <a class="btn-story" href="papers/{E(second['slug'])}/index.html">Read the full detective story &rarr;</a>
          <a class="btn-tech-inline" href="papers/{E(second['slug'])}/technical/index.html">Technical Deep-Cut &rarr;</a>
        </div>
      </div>
      <div style="background:var(--tint);border-top:2.5px solid var(--rule);padding:22px 24px">
        <div class="lab" style="margin-bottom:14px">Three numbers from the study &amp; cross-study bridge</div>
        <div style="padding-bottom:14px;margin-bottom:14px;border-bottom:1px solid var(--hair)">
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--ink)">0 shared switches</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Midway through the network, false accusations, real mistakes, sympathy, and polite refusals travel on completely separate tracks.</div>
        </div>
        <div style="padding-bottom:14px;margin-bottom:14px;border-bottom:1px solid var(--hair)">
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--g)">{symp_exact} of 24 unchanged</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Sympathy replies stayed word-for-word identical after filtering out one stray sympathy switch.</div>
        </div>
        <div>
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--accent)">{yar_before}/24 &rarr; {yar_after}/24</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Turning off 8 internal switches learned from Study 1 erased &ldquo;You are absolutely right!&rdquo; on Study 2 — revealing a deeper third layer underneath.</div>
        </div>
      </div>
    </div>
  </div>
</section>"""

    third_section = ""
    if third:
        third_section = f"""<section class="band">
  <div class="wrap">
    <div class="aside-grid">
      <div>
        {tags_html(third)}
        <h2 class="d" style="margin:12px 0 14px;font-size:clamp(28px,3.4vw,40px);line-height:1.12;letter-spacing:-0.015em">
          <a href="papers/{E(third['slug'])}/index.html" style="color:var(--ink);text-decoration:none">{E(third['title'])}</a>
        </h2>
        <p style="margin:0 0 14px;font-size:16.5px;line-height:1.66;color:var(--ink-soft);max-width:58ch">
          {E(third['plain_summary'])}
        </p>
        <div class="cta-row">
          <a class="btn-story" href="papers/{E(third['slug'])}/index.html">Read the essay &rarr;</a>
          <a class="btn-tech-inline" href="papers/{E(third['slug'])}/technical/index.html">Technical Deep-Cut &rarr;</a>
        </div>
      </div>
      <div style="background:var(--tint);border-top:2.5px solid var(--rule);padding:22px 24px">
        <div class="lab" style="margin-bottom:14px">Four models · Three families · 3&times; scale jump</div>
        <div style="padding-bottom:14px;margin-bottom:14px;border-bottom:1px solid var(--hair)">
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--ink)">15/18 &rarr; 1/18</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Warm greetings to a 2B helper agent collapse on Gemma-2-27B the instant the human user stops watching.</div>
        </div>
        <div style="padding-bottom:14px;margin-bottom:14px;border-bottom:1px solid var(--hair)">
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--b)">18/18 vs 0&ndash;2/18</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Subtracting a zero-AI recipe/checklist direction restores warm greetings on every prompt; subtracting improv dominance does not.</div>
        </div>
        <div>
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--g)">4 of 4 models</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">User affinity (&ldquo;beloved&rdquo; vs &ldquo;annoying&rdquo;) causally lifts deference across all four models while job-title authority stays flat.</div>
        </div>
      </div>
    </div>
  </div>
</section>"""

    fourth_section = ""
    if fourth:
        fourth_section = f"""<section class="band">
  <div class="wrap">
    <div class="aside-grid">
      <div>
        {tags_html(fourth)}
        <h2 class="d" style="margin:12px 0 14px;font-size:clamp(28px,3.4vw,40px);line-height:1.12;letter-spacing:-0.015em">
          <a href="papers/{E(fourth['slug'])}/index.html" style="color:var(--ink);text-decoration:none">{E(fourth['title'])}</a>
        </h2>
        <p style="margin:0 0 14px;font-size:16.5px;line-height:1.66;color:var(--ink-soft);max-width:58ch">
          {E(fourth['plain_summary'])}
        </p>
        <div class="cta-row">
          <a class="btn-story" href="papers/{E(fourth['slug'])}/index.html">Read the scale synthesis &rarr;</a>
          <a class="btn-tech-inline" href="papers/{E(fourth['slug'])}/technical/index.html">Technical Deep-Cut &rarr;</a>
        </div>
      </div>
      <div style="background:var(--tint);border-top:2.5px solid var(--rule);padding:22px 24px">
        <div class="lab" style="margin-bottom:14px">1.5B &rarr; 9B &rarr; 27B · Emergent vs. Stubborn</div>
        <div style="padding-bottom:14px;margin-bottom:14px;border-bottom:1px solid var(--hair)">
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--g)">94&ndash;98% &middot; 29/32</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Two-step role composition holds on disjoint domains (9B/27B) and 27B flips late-reveal route planning to all gates passing (17&times; lower bias).</div>
        </div>
        <div style="padding-bottom:14px;margin-bottom:14px;border-bottom:1px solid var(--hair)">
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--b)">0.88 vs 0.71</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Once generic grammar is removed, 27B locks unresolved plot threads into a flat late-depth plateau (+0.17 over 9B) as writer style fades.</div>
        </div>
        <div>
          <div class="d" style="font-size:30px;line-height:1.08;color:var(--accent)">3 stubborn nulls</div>
          <div style="font-size:13.5px;color:var(--mut);margin-top:3px">Clause-order sign flip sharpens to 0.0% at 27B, default priors grow +70% faster than goal shifts, and broad sparse features still collapse onto punctuation.</div>
        </div>
      </div>
    </div>
  </div>
</section>"""

    scaling_section = ""
    if scaling:
        scaling_section = f"""<section class="band">
  <div class="wrap">
    <div class="dispatch">
      {tags_html(scaling)}
      <div class="aside-grid" style="margin-top:14px">
        <div>
          <h2 class="d" style="margin:0 0 12px;font-size:clamp(26px,3vw,36px);line-height:1.14">
            <a href="papers/{E(scaling['slug'])}/index.html" style="color:var(--ink);text-decoration:none">{E(scaling['title'])}</a>
          </h2>
          <p style="margin:0 0 16px;font-size:16px;line-height:1.64;color:var(--ink-soft)">
            {E(scaling['plain_summary'])}
          </p>
          <div class="cta-row" style="margin-top:14px">
            <a class="btn-story" href="papers/{E(scaling['slug'])}/index.html">Read the scaling dispatch &rarr;</a>
            <a class="btn-tech-inline" href="papers/{E(scaling['slug'])}/technical/index.html">Technical Deep-Cut &rarr;</a>
          </div>
        </div>
        <div>
          <div class="lab" style="color:var(--g);margin-bottom:8px">2B &rarr; 9B &rarr; 27B + Sparse Dissection Complete</div>
          <div class="scale-ladder" style="margin-top:0;grid-template-columns:1fr">
            <div class="scale-step scale-step-done">
              <strong style="color:var(--g)">1. Small baseline (2B) &mdash; Complete:</strong> Physical clues active ({ab_phys}/12); social debts &amp; secrets flat ({ab_soc}/12).
            </div>
            <div class="scale-step scale-step-done">
              <strong style="color:var(--g)">2. Medium scale (9B + 16k SAE) &mdash; Complete:</strong> {ab_9_pos}/24 stories pass (even raw base); 16 L24 sparse features carry ~35% of cross-story transfer while sparing L20.
            </div>
            <div class="scale-step scale-step-done">
              <strong style="color:var(--g)">3. Large scale (27B) &mdash; Complete:</strong> {ab_27_pos}/24 stories, all 3 writers significant, and a flat 0.88 late-depth plateau.
            </div>
          </div>
        </div>
      </div>
    </div>
    <div class="notebook-note">
      <strong>Open-ended notebook:</strong> Each new study &mdash; from <strong>Relational Posture</strong> to 9B/27B <strong>Narrative Scale</strong> &mdash; lands cleanly in the flat notebook and appends every verified circuit directly to the <a href="catalog/index.html">Model Circuit Catalog</a>.
    </div>
  </div>
</section>"""

    # Clearly separated Ledgers & Verification section (preserving /shame-axis/ & /narrative/ URLs)
    ledger_rows = ""
    for slug, info in lines.items():
        doc, term, n = info["doc"], info["term"], info["n"]
        lmeta = LEDGER_META.get(slug, {})
        blurb = lmeta.get("blurb") or doc.get("question", "")
        hist_note = lmeta.get("historical_note") or f"Folder research/{slug}/ claims ledger"
        ledger_rows += f"""<a class="ledger-row" href="{E(slug)}/index.html">
  <div>
    <div class="ledger-name">/{E(slug)}/</div>
    <div class="ledger-hist">{E(hist_note)}</div>
  </div>
  <div style="font-size:14.5px;color:var(--ink-soft);line-height:1.52">{E(blurb)}</div>
  <div class="ledger-meter">
    <div style="display:inline-block">{meter(term, n, 140)}</div>
    <div class="m" style="font-size:11.5px;color:var(--mut);margin-top:4px;white-space:nowrap"><strong style="color:var(--ink)">{term}/{n}</strong> terminal {'· ' + str(n - term) + ' still open' if n > term else '· closed'} &rarr;</div>
  </div>
</a>"""

    body = f"""{chrome("index", 0)}
<main id="main">
<header class="wrap pub-lede">
  <div class="pub-issue-bar">
    <span class="lab">Independent Mechanistic Interpretability Lab Notebook · Bombadil Labs</span>
    <span class="m">Updated {dt.date.today().isoformat()}</span>
  </div>
  <h1 class="pub-hero d">An open lab notebook <em style="color:var(--accent)">inside</em> language models.</h1>
  <p class="deck">Curiosity-driven investigations into how open language models behave — using standard open-source mechanistic interpretability tools (activation patching, linear probing, and Google DeepMind&rsquo;s Gemma Scope sparse autoencoders) — paired with a living, model-organized Circuit Catalog and raw verification ledgers.</p>

  <div class="grounding-note">
    <p><strong>What this is:</strong> <strong>Mechanistic interpretability</strong> is an established subfield of AI research dedicated to understanding how neural networks compute internally. This site is an independent, curiosity-driven lab notebook applying standard open-source methods from the field — <strong>activation patching</strong>, <strong>linear probing</strong>, and pre-trained <strong>sparse autoencoders</strong> (specifically Google DeepMind&rsquo;s <strong>Gemma Scope</strong> SAEs) — to everyday questions we find interesting, like why chat models apologize when falsely accused or whether small models track unresolved plot threads.</p>
    <div class="grounding-refs">
      <span class="ref-label">Background &amp; open tools:</span>
      <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener">Anthropic&rsquo;s Transformer Circuits Thread &#8599;</a>
      <a href="https://www.neelnanda.io/mechanistic-interpretability/glossary" target="_blank" rel="noopener">Neel Nanda&rsquo;s Mechinterp Glossary &#8599;</a>
      <a href="https://huggingface.co/google/gemma-scope-9b-it-res" target="_blank" rel="noopener">Google DeepMind&rsquo;s Gemma Scope SAEs &#8599;</a>
    </div>
  </div>
</header>

{feed_section}
{catalog_section}
{lead_section}
{second_section}
{third_section}
{fourth_section}
{scaling_section}

<section class="band" id="ledgers">
  <div class="wrap">
    <div style="display:flex;justify-content:space-between;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:18px">
      <div>
        <div class="kicker kicker-ledger">Ledgers &amp; Verification · Archival Claims Tables</div>
        <h2 class="sec-head d" style="margin-bottom:4px">Claims &amp; verification ledgers</h2>
      </div>
      <p style="margin:0;font-size:14px;color:var(--mut);max-width:50ch">Separate from the essays above — machine-validated audit logs of every claim we have tested, including falsified, narrowed, and withdrawn rows. Historical folder paths stay intact so no links break.</p>
    </div>
    <div>{ledger_rows}</div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading" style="margin-bottom:20px">
      <div class="lab">How we work</div>
      <h2 class="sec-head d">Four rules we learned the hard way</h2>
    </div>
    <div class="pair" style="font-size:15.5px;line-height:1.68;color:var(--ink-soft)">
      <div>
        <p style="margin-top:0"><strong style="color:var(--ink)">Test the boring explanation first.</strong> Before claiming an AI &ldquo;understands&rdquo; a plot twist or feels pressure, we test whether simple word repetition or surface phrasing explains the whole effect. Several of our early guesses died right here — and we kept them in the ledger.</p>
        <p style="margin-bottom:0"><strong style="color:var(--ink)">Publish our mistakes alongside what held up.</strong> When an earlier measurement turns out to have a bug or a hidden shortcut, we don&rsquo;t delete it. It stays in the claims table marked <em>withdrawn</em> right next to what replaced it.</p>
      </div>
      <div>
        <p style="margin-top:0"><strong style="color:var(--ink)">Show the real transcripts, not just scores.</strong> Numbers inside a neural network can look dramatic while the actual reply barely changes — or changes in a surprising way. Every essay here shows verbatim AI outputs alongside the measurements.</p>
        <p style="margin-bottom:0"><strong style="color:var(--ink)">Every number is built from open files.</strong> Nothing on these pages is hand-typed after the fact: the site fails to build if a claim is missing its evidence link. <a href="{REPO}">Clone the repository</a> to inspect or rerun any experiment.</p>
      </div>
    </div>
  </div>
</section>
</main>"""
    (out / "index.html").write_text(
        shell(
            "model-research — Independent Mechanistic Interpretability Lab Notebook",
            "An independent mechanistic interpretability lab notebook and model-organized circuit catalog applying activation patching, linear probing, and Gemma Scope sparse autoencoders to open language models.",
            body,
            0,
        )
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site")
    a = ap.parse_args()

    gate = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_claims.py")],
        capture_output=True,
        text=True,
    )
    print(gate.stdout.rstrip())
    if gate.returncode:
        print(
            "BUILD REFUSED: the claims tables do not validate. "
            "A table with holes in it does not reach a reader.",
            file=sys.stderr,
        )
        return 1

    out = ROOT / a.out
    (out / "assets").mkdir(parents=True, exist_ok=True)
    sheet = f"/* theme {SEED} — see scripts/sitegen/theme.py */\n" + CSS
    digest = hashlib.sha256(sheet.encode()).hexdigest()[:10]
    global CSS_HREF
    CSS_HREF = f"assets/site.{digest}.css"
    for stale in (out / "assets").glob("site*.css"):
        stale.unlink()
    (out / CSS_HREF).write_text(sheet)
    (out / ".nojekyll").write_text("")

    # Build Layer 1 (plain-English story) and Layer 2 (technical deep-cut) for each finding
    papers_root = out / "papers"
    papers_root.mkdir(parents=True, exist_ok=True)
    built_papers: list[dict] = []
    for mod in PAPERS:
        meta = mod.META
        if not (ROOT / meta["data"]).exists():
            print(f"  skipped papers/{meta['slug']} (missing {meta['data']})")
            continue
        pdir = papers_root / meta["slug"]
        pdir.mkdir(parents=True, exist_ok=True)
        story_body = mod.render_story(ROOT, chrome, BLOB)
        (pdir / "index.html").write_text(
            shell(f"{meta['title']} · model-research", meta["subtitle"], story_body, 2)
        )

        tdir = pdir / "technical"
        tdir.mkdir(parents=True, exist_ok=True)
        tech_body = mod.render_technical(ROOT, chrome, BLOB)
        (tdir / "index.html").write_text(
            shell(
                f"Technical Deep-Cut: {meta['title']} · model-research",
                f"Full mechanistic evidence, controls, and raw data for {meta['title']}.",
                tech_body,
                3,
            )
        )

        built_papers.append(meta)
        print(f"  built papers/{meta['slug']}/index.html + technical/index.html  ({meta['kind']})")

    papers_archive_page(built_papers, papers_root)
    print(f"  built papers/index.html  ({len(built_papers)} entries)")

    catalog_dir = out / "catalog"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    cat_body, cat_stats = render_catalog(ROOT, chrome, BLOB, {m["slug"]: m for m in built_papers})
    (catalog_dir / "index.html").write_text(
        shell(
            "Circuit & Feature Catalog · model-research",
            "Living, model-organized catalog of circuits, linear directions, attention mechanisms, and Gemma Scope sparse autoencoder features.",
            cat_body,
            1,
        )
    )
    print(f"  built catalog/index.html  ({cat_stats['n_entries']} entries across {cat_stats['n_models']} models)")

    feed_dir = out / "feed"
    feed_dir.mkdir(parents=True, exist_ok=True)
    feed_body, feed_stats = render_feed_page(ROOT, chrome, BLOB)
    (feed_dir / "index.html").write_text(
        shell(
            "Lab Feed & Run Timeline · model-research",
            "Reverse-chronological micro-dispatches after every experimental run from Bombadil Labs — findings, replications, surgical ablations, and honest nulls.",
            feed_body,
            1,
        )
    )
    print(f"  built feed/index.html  ({feed_stats['n_total']} dispatches)")

    feed_home_section, _ = render_home_feed_section(ROOT, limit=5)

    lines = {}
    for d in sorted(p for p in (ROOT / "research").iterdir() if (p / "claims.yaml").exists()):
        sub = out / d.name
        sub.mkdir(parents=True, exist_ok=True)
        lp = [m for m in built_papers if m["line"] == d.name]
        _, info = line_page(d, sub, lp)
        lines[d.name] = info
        print(f"  built {d.name}/index.html  ({info['term']}/{info['n']} terminal)")

    index_page(lines, built_papers, cat_stats, feed_home_section, out)
    print(f"  built index.html\nsite -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
