"""Living, model-organized Circuit & Feature Catalog renderer (/catalog/index.html)."""
from __future__ import annotations

import html
import pathlib
import re
import yaml

E = lambda s: html.escape(str(s), quote=False)


def model_anchor(model_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", str(model_id).lower()).strip("-")
    return f"model-{slug}"

STATUS_META = {
    "causal": ("Causal", "badge-causal", "Verified by targeted activation patching, steering, or sparse feature ablation against pass-through & random controls."),
    "correlational": ("Correlational", "badge-correlational", "Measured via out-of-domain linear probes, sparse feature activations, or attention patterns; causal isolation pending or cohort-level."),
    "negative_contrast": ("Negative / Contrast", "badge-negative", "Informative null or cross-family divergence — where a predicted mechanism is absent, upstream/inert, or behaves oppositely."),
}

KIND_LABELS = {
    "sae_feature": "SAE Feature",
    "sae_feature_set": "SAE Feature Set",
    "mlp_bottleneck": "MLP Bottleneck",
    "linear_direction": "Linear Direction",
    "attention_mechanism": "Attention Mechanism",
}

CATALOG_FILTER_JS = """<script>
(function(){
  document.addEventListener('DOMContentLoaded', function() {
    const btns = Array.from(document.querySelectorAll('.filter-btn[data-model]'));
    const groups = Array.from(document.querySelectorAll('.model-group[data-model]'));
    if (!btns.length || !groups.length) return;
    function apply(target) {
      btns.forEach(function(b) {
        b.setAttribute('aria-pressed', b.getAttribute('data-model') === target ? 'true' : 'false');
      });
      groups.forEach(function(g) {
        const show = target === 'all' || g.getAttribute('data-model') === target;
        g.hidden = !show;
      });
    }
    btns.forEach(function(b) {
      b.addEventListener('click', function() {
        apply(b.getAttribute('data-model') || 'all');
      });
    });
  });
})();
</script>"""


def load_catalog(root: pathlib.Path) -> dict:
    path = root / "research" / "catalog.yaml"
    return yaml.safe_load(path.read_text())


def _as_list(val) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        return [val]
    return []


def render_catalog(root: pathlib.Path, chrome_fn, blob_url: str, papers_by_slug: dict[str, dict]) -> tuple[str, dict]:
    doc = load_catalog(root)
    models = doc.get("models", [])
    entries = doc.get("entries", [])

    by_model: dict[str, list[dict]] = {m["id"]: [] for m in models}
    for e in entries:
        by_model.setdefault(e["model"], []).append(e)

    n_total = len(entries)
    n_causal = sum(1 for e in entries if e["evidence_status"] == "causal")
    n_corr = sum(1 for e in entries if e["evidence_status"] == "correlational")
    n_neg = sum(1 for e in entries if e["evidence_status"] == "negative_contrast")

    # Model filter buttons (vanilla JS; all models visible by default when JS is disabled)
    filter_buttons = [
        f'<button type="button" class="filter-btn" data-model="all" aria-pressed="true">'
        f'All models <span class="f-count">({n_total})</span></button>'
    ]
    for m in models:
        cnt = len(by_model.get(m["id"], []))
        filter_buttons.append(
            f'<button type="button" class="filter-btn" data-model="{E(m["id"])}" aria-pressed="false">'
            f'{E(m["display_name"])} <span class="f-count">({cnt})</span></button>'
        )

    # Render model groups & collect per-model summary stats for the front page
    groups_html = []
    model_summaries = []
    for m in models:
        mid = m["id"]
        mentries = by_model.get(mid, [])
        if not mentries:
            continue
        m_anchor = model_anchor(mid)
        model_summaries.append({
            "id": mid,
            "anchor": m_anchor,
            "display_name": m["display_name"],
            "family": m.get("family", ""),
            "n_entries": len(mentries),
            "n_causal": sum(1 for e in mentries if e["evidence_status"] == "causal"),
            "n_correlational": sum(1 for e in mentries if e["evidence_status"] == "correlational"),
            "n_negative": sum(1 for e in mentries if e["evidence_status"] == "negative_contrast"),
        })

        cards = []
        for e in mentries:
            st_key = e["evidence_status"]
            st_label, st_cls, _ = STATUS_META[st_key]
            kind_label = KIND_LABELS.get(e["kind"], e["kind"])
            slug = e["paper_slug"]
            paper = papers_by_slug.get(slug, {})
            paper_title = paper.get("title", slug)
            paper_topic = paper.get("topic", "")
            topic_pill = f'<span class="topic-tag">{E(paper_topic)}</span>' if paper_topic else ""

            data_links = "".join(
                f'<a class="m" style="font-size:11.5px" href="{E(blob_url)}/{E(p)}">'
                f'{E(pathlib.Path(p).parent.name + "/" + pathlib.Path(p).name)}</a>'
                for p in _as_list(e["source_data"])
            )
            note_links = "".join(
                f'<a class="m" style="font-size:11.5px" href="{E(blob_url)}/{E(p)}">'
                f'{E(pathlib.Path(p).name)}</a>'
                for p in _as_list(e["source_note"])
            )
            ext_link = ""
            if e.get("external_url"):
                ext_lbl = "Gemma Scope on Hugging Face" if "gemma-scope" in e["external_url"] else "Model on Hugging Face"
                ext_link = f'<a href="{E(e["external_url"])}" target="_blank" rel="noopener">{E(ext_lbl)} &#8599;</a>'

            cards.append(f"""<article class="entry-card" id="{E(e['id'])}" data-status="{E(st_key)}">
  <div class="entry-top">
    <h3 class="entry-name">{E(e['name'])}</h3>
    <div class="entry-badges">
      <span class="badge {st_cls}">{E(st_label)}</span>
      <span class="kind-pill">{E(kind_label)}</span>
      {topic_pill}
    </div>
  </div>
  <div class="entry-location">{E(e['location'])}</div>
  <p class="entry-summary">{E(e['summary'])}</p>
  <details class="entry-details">
    <summary>Measured numbers, controls &amp; caveats</summary>
    <div class="entry-tech-body">
      <p><strong>Key numbers &amp; controls:</strong> {E(e['key_numbers'])}</p>
      <p><strong>Honest caveats:</strong> {E(e['caveats'])}</p>
      <p class="m" style="font-size:11.5px;color:var(--mut)">Model: {E(e['model'])} &middot; Revision: {E(e['revision'])}</p>
      <div class="entry-links">
        <a href="../papers/{E(slug)}/index.html">Notebook Essay: {E(paper_title)} &rarr;</a>
        <a href="../papers/{E(slug)}/technical/index.html">Technical Deep-Cut &rarr;</a>
        {data_links}
        {note_links}
        {ext_link}
      </div>
    </div>
  </details>
</article>""")

        sae_bit = f' &middot; SAEs: <a href="{E(m["sae_url"])}" target="_blank" rel="noopener">{E(m["sae_release"])}</a>' if m.get("sae_release") and m.get("sae_url") else ""
        hf_bit = f'<a href="{E(m["hf_url"])}" target="_blank" rel="noopener">{E(mid)} &#8599;</a>' if m.get("hf_url") else E(mid)

        groups_html.append(f"""<section class="model-group" id="{E(m_anchor)}" data-model="{E(mid)}">
  <div class="wrap">
    <div class="model-header">
      <h2 class="model-title d">{E(m['display_name'])}</h2>
      <span class="m" style="font-size:12.5px;color:var(--mut)">{len(mentries)} {'entry' if len(mentries) == 1 else 'entries'} &middot; {E(m.get('family', ''))}</span>
    </div>
    <div class="model-meta">
      <span>Checkpoint: {hf_bit}</span>
      <span>SHA: <code>{E(m['revision'])}</code>{sae_bit}</span>
    </div>
    <p style="margin:0 0 20px;font-size:15px;color:var(--mut);max-width:74ch">{E(m.get('blurb', ''))}</p>
    <div class="entry-list">
      {"".join(cards)}
    </div>
  </div>
</section>""")

    body = f"""{chrome_fn("Circuit Catalog", 1, active="catalog")}
<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="kicker kicker-tech">Unifying Artifact · research/catalog.yaml</div>
  <h1 class="story-title d" style="max-width:26ch">Model Circuit &amp; Feature Catalog</h1>
  <p class="deck" style="max-width:74ch">The unifying, model-organized index across every standalone investigation in our Lab Notebook. Whether a study tests conversational reflexes, narrative tension, or relational posture, every verified internal bottleneck, linear direction, attention pattern, and Google DeepMind <a href="https://huggingface.co/google/gemma-scope-9b-it-res" target="_blank" rel="noopener">Gemma Scope</a> sparse autoencoder feature — along with informative nulls — lands here grouped by model checkpoint.</p>

  <div class="stat-strip" style="margin-top:22px">
    <div class="stat-item">
      <div class="stat-num m" style="font-size:26px">{len(models)} models</div>
      <div class="stat-cap">Gemma 2 (2B, 9B &amp; 27B), Qwen 3 (8B), and Llama 3.1 (8B)</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:26px">{n_causal} causal</div>
      <div class="stat-cap">Verified via patching, steering, or sparse ablation against controls</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:26px">{n_corr} correlational</div>
      <div class="stat-cap">Out-of-domain probes, attention peaks, or sparse feature profiles</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:26px">{n_neg} negative / contrast</div>
      <div class="stat-cap">Informative nulls &amp; cross-family divergences kept alongside hits</div>
    </div>
  </div>

  <div style="margin-top:18px">
    <div class="lab" style="margin-bottom:6px">Filter by model</div>
    <div class="catalog-filters" role="group" aria-label="Filter catalog entries by model">
      {"".join(filter_buttons)}
    </div>
  </div>

  <div class="legend" style="margin-top:14px">
    <span><span class="badge badge-causal">Causal</span> Patching / steering / SAE ablation verified</span>
    <span><span class="badge badge-correlational">Correlational</span> Probe / activation / attention readout</span>
    <span><span class="badge badge-negative">Negative / Contrast</span> Informative null or cross-family split</span>
  </div>
</header>

{"".join(groups_html)}

<section class="band-tint">
  <div class="wrap">
    <div class="reading">
      <div class="lab">How this living catalog stays honest</div>
      <h2 class="sec-head d" style="margin-bottom:10px">Compiled directly from committed data</h2>
      <p style="margin:0 0 12px;font-size:15px;line-height:1.66;color:var(--ink-soft)">This page is generated directly from <a href="{E(blob_url)}/research/catalog.yaml"><code>research/catalog.yaml</code></a>. Before any update reaches the site, <a href="{E(blob_url)}/tests/lsx/test_catalog.py"><code>tests/lsx/test_catalog.py</code></a> verifies every required field, evidence status, parent notebook essay link, and cited JSON/note file path in the repository.</p>
      <p style="margin:0;font-size:14.5px;line-height:1.62;color:var(--mut)">Every new standalone investigation in the Lab Notebook (from 9B/27B scaling studies to new topics like relational posture) appends its verified circuits, features, and informative negative contrasts here in three steps: add an entry to <code>research/catalog.yaml</code>, validate with <code>pytest tests/lsx/test_catalog.py</code>, and rebuild with <code>python scripts/build_pages.py</code>.</p>
    </div>
  </div>
</section>
</main>
{CATALOG_FILTER_JS}"""

    stats = {
        "n_models": len(models),
        "n_entries": n_total,
        "n_causal": n_causal,
        "n_correlational": n_corr,
        "n_negative": n_neg,
        "models": model_summaries,
    }
    return body, stats
