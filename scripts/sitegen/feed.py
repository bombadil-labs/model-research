"""Lab Feed & Run Timeline loader, validator, and HTML renderers (/feed/index.html + homepage strip)."""
from __future__ import annotations

import html
import pathlib
import re

import yaml

E = lambda s: html.escape(str(s), quote=False)

VALID_KINDS = ("finding", "scale-up", "surgery", "replication", "null", "site")

KIND_META = {
    "finding": ("Finding", "feed-kind-finding", "findings"),
    "scale-up": ("Scale-up", "feed-kind-scale-up", "findings"),
    "surgery": ("Surgery", "feed-kind-surgery", "interventions"),
    "replication": ("Replication", "feed-kind-replication", "interventions"),
    "null": ("Null / Caveat", "feed-kind-null", "nulls"),
    "site": ("Site / Tooling", "feed-kind-site", "site"),
}

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2})?$")
MAX_HEADLINE_LEN = 100

FEED_FILTER_JS = """<script>
(function(){
  document.addEventListener('DOMContentLoaded', function() {
    const kindBtns = Array.from(document.querySelectorAll('.filter-btn[data-kind]'));
    const modelBtns = Array.from(document.querySelectorAll('.filter-btn[data-model]'));
    const items = Array.from(document.querySelectorAll('.feed-item[data-kind]'));
    const countEl = document.getElementById('feed-visible-count');
    const emptyEl = document.getElementById('feed-empty');
    const resetBtn = document.getElementById('feed-reset');
    if (!items.length) return;
    let activeKind = 'all';
    let activeModel = 'all';

    function apply() {
      kindBtns.forEach(function(b) {
        b.setAttribute('aria-pressed', b.getAttribute('data-kind') === activeKind ? 'true' : 'false');
      });
      modelBtns.forEach(function(b) {
        b.setAttribute('aria-pressed', b.getAttribute('data-model') === activeModel ? 'true' : 'false');
      });
      let shown = 0;
      items.forEach(function(it) {
        const k = it.getAttribute('data-kind') || '';
        const grp = it.getAttribute('data-group') || '';
        const ms = (it.getAttribute('data-models') || '').split('|').filter(Boolean);
        const okKind = activeKind === 'all' || k === activeKind || grp === activeKind;
        const okModel = activeModel === 'all' || ms.indexOf(activeModel) !== -1;
        const show = okKind && okModel;
        it.hidden = !show;
        if (show) shown += 1;
      });
      if (countEl) {
        countEl.textContent = shown === items.length
          ? 'Showing all ' + items.length + ' dispatches'
          : 'Showing ' + shown + ' of ' + items.length + ' dispatches';
      }
      if (emptyEl) emptyEl.hidden = shown > 0;
    }

    kindBtns.forEach(function(b) {
      b.addEventListener('click', function() {
        activeKind = b.getAttribute('data-kind') || 'all';
        apply();
      });
    });
    modelBtns.forEach(function(b) {
      b.addEventListener('click', function() {
        activeModel = b.getAttribute('data-model') || 'all';
        apply();
      });
    });
    if (resetBtn) {
      resetBtn.addEventListener('click', function() {
        activeKind = 'all';
        activeModel = 'all';
        apply();
      });
    }
  });
})();
</script>"""


def resolve_feed_url(url: str, depth: int) -> tuple[str, bool]:
    """Resolve a feed link URL cleanly from any page depth (`0` for `/`, `1` for `/feed/`).

    External `http(s)://` URLs pass through unchanged. Site-relative paths like
    `papers/absentials/` or `catalog/#model-google-gemma-2-27b-it` get `index.html`
    appended on directory paths and `"../" * depth` prepended so links work identically
    on GitHub Pages and local file previews.
    """
    raw = str(url).strip()
    if raw.startswith(("https://", "http://")):
        return raw, True
    path_part, sep, frag = raw.partition("#")
    path_part = path_part.lstrip("/")
    if not path_part:
        path_part = "index.html"
    elif path_part.endswith("/"):
        path_part = path_part + "index.html"
    up = "../" * depth
    return f"{up}{path_part}{sep}{frag}", False


def validate_feed_doc(doc: dict) -> list[str]:
    """Validate parsed `research/feed.yaml` structure and return a list of error strings."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["feed.yaml must parse to a YAML mapping"]
    if doc.get("version") != 1:
        errors.append(f"Expected version: 1, got {doc.get('version')!r}")
    posts = doc.get("posts")
    if not isinstance(posts, list) or not posts:
        return errors + ["`posts` must be a non-empty list"]

    seen_ids: set[str] = set()
    prev_sort_key: str | None = None

    for idx, p in enumerate(posts):
        if not isinstance(p, dict):
            errors.append(f"Post {idx} must be a mapping")
            continue
        pid = p.get("id", f"<index {idx}>")

        # id
        if not isinstance(p.get("id"), str) or not SLUG_RE.match(p["id"]):
            errors.append(f"{pid}: `id` must be a lower-case hyphen slug")
        elif p["id"] in seen_ids:
            errors.append(f"{pid}: duplicate post id")
        else:
            seen_ids.add(p["id"])

        # date (newest-first non-increasing)
        date_val = p.get("date")
        if not isinstance(date_val, str) or not DATE_RE.match(date_val):
            errors.append(f"{pid}: `date` must match YYYY-MM-DD or YYYY-MM-DD HH:MM ({date_val!r})")
        else:
            sort_key = date_val if len(date_val) == 16 else date_val + " 00:00"
            if prev_sort_key is not None and sort_key > prev_sort_key:
                errors.append(f"{pid}: posts must be ordered newest-first ({date_val} > previous {prev_sort_key})")
            prev_sort_key = sort_key

        # kind
        kind = p.get("kind")
        if kind not in VALID_KINDS:
            errors.append(f"{pid}: invalid kind {kind!r} (valid: {', '.join(VALID_KINDS)})")

        # models
        models = p.get("models")
        if not isinstance(models, list) or not models or not all(isinstance(m, str) and m.strip() for m in models):
            errors.append(f"{pid}: `models` must be a non-empty list of non-empty strings")

        # headline
        hl = p.get("headline")
        if not isinstance(hl, str) or not hl.strip():
            errors.append(f"{pid}: missing or empty `headline`")
        elif len(hl.strip()) > MAX_HEADLINE_LEN:
            errors.append(f"{pid}: `headline` exceeds {MAX_HEADLINE_LEN} chars ({len(hl.strip())})")

        # body
        body = p.get("body")
        if not isinstance(body, str) or not body.strip():
            errors.append(f"{pid}: missing or empty `body`")

        # links
        links = p.get("links")
        if not isinstance(links, list) or not links:
            errors.append(f"{pid}: `links` must be a non-empty list of {{label, url}} mappings")
        else:
            for lidx, lk in enumerate(links):
                if not isinstance(lk, dict):
                    errors.append(f"{pid}: link[{lidx}] must be a mapping")
                    continue
                lbl = lk.get("label")
                url = lk.get("url")
                if not isinstance(lbl, str) or not lbl.strip():
                    errors.append(f"{pid}: link[{lidx}] missing non-empty `label`")
                if not isinstance(url, str) or not url.strip():
                    errors.append(f"{pid}: link[{lidx}] missing non-empty `url`")
                elif not url.startswith(("https://", "http://")):
                    if url.startswith("/") or ".." in url.split("/"):
                        errors.append(f"{pid}: internal link url must be clean site-relative without leading / or .. ({url!r})")

    return errors


def load_feed(root: pathlib.Path) -> dict:
    """Load and validate `research/feed.yaml`, returning the parsed document."""
    path = root / "research" / "feed.yaml"
    doc = yaml.safe_load(path.read_text())
    errs = validate_feed_doc(doc)
    if errs:
        raise ValueError("Invalid research/feed.yaml:\n  - " + "\n  - ".join(errs))
    return doc


def _format_date(date_str: str) -> str:
    """Format YYYY-MM-DD or YYYY-MM-DD HH:MM cleanly for tabular display."""
    if " " in date_str:
        d, t = date_str.split(" ", 1)
        return f'{E(d)} <span class="feed-time">{E(t)}</span>'
    return E(date_str)


def _render_post(post: dict, depth: int, compact: bool = False) -> str:
    kind = post["kind"]
    k_label, k_cls, k_group = KIND_META[kind]
    models = post["models"]
    models_attr = "|".join(models)
    model_pills = "".join(f'<span class="feed-model">{E(m)}</span>' for m in models)

    link_bits = []
    for lk in post["links"]:
        href, is_ext = resolve_feed_url(lk["url"], depth)
        if is_ext:
            link_bits.append(
                f'<a class="feed-link feed-link-ext" href="{E(href)}" target="_blank" rel="noopener">'
                f'{E(lk["label"])} &#8599;</a>'
            )
        else:
            link_bits.append(
                f'<a class="feed-link" href="{E(href)}">{E(lk["label"])} &rarr;</a>'
            )

    hl_tag = "h3" if compact else "h2"
    compact_cls = " feed-item-compact" if compact else ""
    item_id = f' id="{E(post["id"])}"' if not compact else ""

    return f"""<article class="feed-item{compact_cls}"{item_id} data-kind="{E(kind)}" data-group="{E(k_group)}" data-models="{E(models_attr)}">
  <span class="feed-node feed-node-{E(kind)}" aria-hidden="true"></span>
  <div class="feed-meta">
    <time class="feed-date m" datetime="{E(post['date'].replace(' ', 'T'))}">{_format_date(post['date'])}</time>
    <span class="feed-kind {k_cls}">{E(k_label)}</span>
    <span class="feed-models">{model_pills}</span>
  </div>
  <{hl_tag} class="feed-headline d">{E(post['headline'])}</{hl_tag}>
  <p class="feed-body">{E(post['body'])}</p>
  <div class="feed-links">{"".join(link_bits)}</div>
</article>"""


def render_home_feed_section(root: pathlib.Path, limit: int = 5) -> tuple[str, dict]:
    """Render the homepage compact latest-N Lab Feed timeline strip."""
    doc = load_feed(root)
    posts = doc["posts"]
    recent = posts[:limit]
    total = len(posts)

    items_html = "".join(_render_post(p, depth=0, compact=True) for p in recent)

    section = f"""<section class="band-heavy" id="feed" style="padding-top:clamp(26px,4vw,42px)">
  <div class="wrap">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;gap:14px 28px;flex-wrap:wrap;margin-bottom:22px">
      <div style="max-width:64ch">
        <div class="kicker">Lab Feed · Latest Dispatches</div>
        <h2 class="sec-head d" style="margin-bottom:6px">
          <a href="feed/index.html" style="color:var(--ink);text-decoration:none">Recent runs from the bench</a>
        </h2>
        <p style="margin:0;font-size:15px;line-height:1.58;color:var(--mut)">Concise post-run notes after every experiment — hits, replications, surgical ablations, and informative nulls — with direct links to essays, technical deep-cuts, and catalog entries.</p>
      </div>
      <div class="cta-row" style="margin-top:0">
        <a class="btn-story" href="feed/index.html">View full lab feed ({total} posts) &rarr;</a>
      </div>
    </div>
    <div class="feed-stream feed-stream-home">
      {items_html}
    </div>
    <div class="feed-home-footer">
      <a class="btn-story" href="feed/index.html">View full lab feed ({total} posts) &rarr;</a>
      <span class="m" style="font-size:12px;color:var(--mut)">Showing {len(recent)} most recent &middot; compiled from <code>research/feed.yaml</code></span>
    </div>
  </div>
</section>"""

    stats = {
        "n_total": total,
        "n_home": len(recent),
        "latest_date": posts[0]["date"],
        "earliest_date": posts[-1]["date"],
    }
    return section, stats


def render_feed_page(root: pathlib.Path, chrome_fn, blob_url: str) -> tuple[str, dict]:
    """Render the full `/feed/index.html` timeline page."""
    doc = load_feed(root)
    posts = doc["posts"]
    total = len(posts)

    n_findings = sum(1 for p in posts if p["kind"] in ("finding", "scale-up"))
    n_interventions = sum(1 for p in posts if p["kind"] in ("surgery", "replication"))
    n_nulls = sum(1 for p in posts if p["kind"] == "null")
    n_site = sum(1 for p in posts if p["kind"] == "site")

    # Collect models appearing in >= 2 posts (plus key scale-up models) in stable frequency order
    model_counts: dict[str, int] = {}
    for p in posts:
        for m in p["models"]:
            model_counts[m] = model_counts.get(m, 0) + 1
    featured_models = [m for m, c in sorted(model_counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= 2]

    kind_buttons = [
        f'<button type="button" class="filter-btn" data-kind="all" aria-pressed="true">'
        f'All dispatches <span class="f-count">({total})</span></button>',
        f'<button type="button" class="filter-btn" data-kind="findings" aria-pressed="false">'
        f'Findings &amp; Scale-ups <span class="f-count">({n_findings})</span></button>',
        f'<button type="button" class="filter-btn" data-kind="interventions" aria-pressed="false">'
        f'Surgery &amp; Replications <span class="f-count">({n_interventions})</span></button>',
        f'<button type="button" class="filter-btn" data-kind="nulls" aria-pressed="false">'
        f'Nulls &amp; Caveats <span class="f-count">({n_nulls})</span></button>',
    ]
    if n_site:
        kind_buttons.append(
            f'<button type="button" class="filter-btn" data-kind="site" aria-pressed="false">'
            f'Site &amp; Tooling <span class="f-count">({n_site})</span></button>'
        )

    model_buttons = [
        '<button type="button" class="filter-btn filter-btn-quiet" data-model="all" aria-pressed="true">All models</button>'
    ]
    for m in featured_models:
        model_buttons.append(
            f'<button type="button" class="filter-btn filter-btn-quiet" data-model="{E(m)}" aria-pressed="false">'
            f'{E(m)} <span class="f-count">({model_counts[m]})</span></button>'
        )

    items_html = "".join(_render_post(p, depth=1, compact=False) for p in posts)

    earliest = posts[-1]["date"].split(" ")[0]
    latest = posts[0]["date"].split(" ")[0]

    body = f"""{chrome_fn("Lab Feed", 1, active="feed")}
<main id="main">
<header class="wrap pub-lede" style="padding-bottom:26px">
  <div class="kicker">Chronological Run Log · research/feed.yaml</div>
  <h1 class="story-title d" style="max-width:26ch">Lab Feed &amp; Run Timeline</h1>
  <p class="deck" style="max-width:72ch">A reverse-chronological stream of concise dispatches logged after every experimental run — verified findings, cross-family replications, surgical feature ablations, and honest nulls — linking directly to our <a href="../papers/index.html">Lab Notebook</a>, <a href="../catalog/index.html">Circuit Catalog</a>, and primary repository notes.</p>

  <div class="stat-strip" style="margin-top:22px">
    <div class="stat-item">
      <div class="stat-num m" style="font-size:26px">{total} dispatches</div>
      <div class="stat-cap">Spanning {E(earliest)} through {E(latest)}</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-blue" style="font-size:26px">{n_findings} findings</div>
      <div class="stat-cap">Core discoveries &amp; multi-scale emergence curves</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-green" style="font-size:26px">{n_interventions} surgery / repl.</div>
      <div class="stat-cap">Sparse feature ablations &amp; cross-family replications</div>
    </div>
    <div class="stat-item">
      <div class="stat-num m stat-num-accent" style="font-size:26px">{n_nulls} nulls &amp; caveats</div>
      <div class="stat-cap">Falsifications, baseline nulls &amp; instrument withdrawals</div>
    </div>
  </div>

  <div style="margin-top:18px">
    <div class="lab" style="margin-bottom:6px">Filter by dispatch type</div>
    <div class="catalog-filters" role="group" aria-label="Filter feed by dispatch type">
      {"".join(kind_buttons)}
    </div>
  </div>

  <div style="margin-top:12px">
    <div class="lab" style="margin-bottom:6px">Filter by model</div>
    <div class="catalog-filters" style="margin-top:6px" role="group" aria-label="Filter feed by model">
      {"".join(model_buttons)}
    </div>
  </div>
</header>

<section class="band-heavy" style="padding-top:clamp(24px,4vw,38px)">
  <div class="wrap">
    <div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:22px">
      <div id="feed-visible-count" class="m" style="font-size:12.5px;color:var(--mut)">Showing all {total} dispatches</div>
      <a class="btn-tech-inline" href="{E(blob_url)}/research/feed.yaml">research/feed.yaml &rarr;</a>
    </div>
    <div class="feed-stream">
      {items_html}
    </div>
    <div id="feed-empty" class="notebook-note" hidden>
      No dispatches match that filter combination. <button id="feed-reset" type="button" class="filter-btn" style="margin-left:8px">Show all dispatches</button>
    </div>
  </div>
</section>

<section class="band-tint">
  <div class="wrap">
    <div class="reading">
      <div class="lab">How this feed stays current</div>
      <h2 class="sec-head d" style="margin-bottom:10px">Appended after every run, validated at build time</h2>
      <p style="margin:0 0 12px;font-size:15px;line-height:1.66;color:var(--ink-soft)">This timeline is compiled directly from <a href="{E(blob_url)}/research/feed.yaml"><code>research/feed.yaml</code></a>. Before any update reaches GitHub Pages, <a href="{E(blob_url)}/tests/lsx/test_feed.py"><code>tests/lsx/test_feed.py</code></a> validates the schema, chronological order, unique slugs, and every single internal link and anchor target in the built site.</p>
      <p style="margin:0;font-size:14.5px;line-height:1.62;color:var(--mut)">Every experimental run or PR prepends a short, honest dispatch to <code>research/feed.yaml</code> alongside any new <a href="../catalog/index.html">Model Circuit Catalog</a> entries, so the five newest runs surface immediately on the front page.</p>
    </div>
  </div>
</section>
</main>
{FEED_FILTER_JS}"""

    stats = {
        "n_total": total,
        "n_findings": n_findings,
        "n_interventions": n_interventions,
        "n_nulls": n_nulls,
        "n_site": n_site,
    }
    return body, stats
