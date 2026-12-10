"""Zero-dependency editorial & scientific visuals styled with theme.py CSS variables.

Contains two clean families:
  - Layer 1 (General-Audience Editorial): dot_ratio_chart, simple_bar_comparison,
    taxonomy_flow_diagram — instantly readable without any technical background.
    Row-based visuals use responsive HTML/CSS flex headers so left titles and
    right value labels can never collide or clip on desktop or mobile.
  - Layer 2 (Technical Deep-Cut): line_chart, diverging_bar_chart, heatmap_chart —
    full quantitative scientific SVG charts with automatic padding, data-range
    clamping, smart annotation anchoring, and tick de-collision.
"""
from __future__ import annotations

import html
import math
from typing import Sequence

E = lambda s: html.escape(str(s), quote=False)
EA = lambda s: html.escape(str(s), quote=True)


# ---------------------------------------------------------------- Text width estimation helpers
_NARROW_CHARS = set("ilI1.,:;!'|()[]{} tfrj")
_WIDE_CHARS = set("WM@%—–→←↔Δ⊥≥≤×…")


def _est_text_w(text: str, font_size: float, *, mono: bool = False) -> float:
    """Conservative rendered SVG text width estimate in viewBox px."""
    s = str(text)
    if not s:
        return 0.0
    if mono:
        # IBM Plex Mono advance is ~0.60em; use 0.65em for safe clearance
        return len(s) * font_size * 0.65
    total = 0.0
    for ch in s:
        if ch in _WIDE_CHARS:
            total += 0.88
        elif ch in _NARROW_CHARS:
            total += 0.38
        elif ch.isupper() or ch.isdigit():
            total += 0.68
        else:
            total += 0.58
    return total * font_size * 1.06


def _filter_non_overlapping_ticks(
    ticks: Sequence[float],
    x_fn,
    fmt_fn,
    *,
    font_size: float = 10.5,
    min_gap: float = 8.0,
    x_min_bound: float = 4.0,
    x_max_bound: float = 10000.0,
) -> list[tuple[float, float, str]]:
    """Return subset of `(val, xp, label)` ticks guaranteed not to overlap or clip.

    Prioritizes keeping 0 (if present), then the first and last ticks, then interior ticks.
    """
    candidates: list[tuple[int, float, float, str, float]] = []
    for idx, v in enumerate(ticks):
        lbl = fmt_fn(v)
        xp = float(x_fn(v))
        w = _est_text_w(lbl, font_size, mono=True)
        candidates.append((idx, float(v), xp, lbl, w))

    # Priority order: 0 first, then endpoints, then interior left-to-right
    n = len(candidates)
    order: list[int] = []
    for i, (_, v, _, _, _) in enumerate(candidates):
        if abs(v) < 1e-9:
            order.append(i)
    for ep in (0, n - 1):
        if 0 <= ep < n and ep not in order:
            order.append(ep)
    for i in range(n):
        if i not in order:
            order.append(i)

    kept_intervals: list[tuple[float, float]] = []
    kept_indices: set[int] = set()
    for i in order:
        _, _, xp, _, w = candidates[i]
        left = xp - w / 2.0
        right = xp + w / 2.0
        if left < x_min_bound or right > x_max_bound:
            continue
        if any(not (right + min_gap <= kl or left - min_gap >= kr) for kl, kr in kept_intervals):
            continue
        kept_intervals.append((left, right))
        kept_indices.add(i)

    return [
        (candidates[i][1], candidates[i][2], candidates[i][3])
        for i in range(n)
        if i in kept_indices
    ]


# ---------------------------------------------------------------- Layer 1: Editorial Visuals
def dot_ratio_chart(
    rows: Sequence[dict],
    *,
    width: int = 560,
    aria_label: str = "Proportional count comparison",
) -> str:
    """Plain-English dot-row visual (e.g. 24 of 24 vs 1 of 24).

    Uses responsive HTML/CSS flex headers paired with crisp inline SVG dot tracks so
    long titles and right-aligned value labels never collide or clip on any viewport.

    Each row: `{label, count, total, color, sublabel (optional), right_text (optional)}`.
    """
    strip_w = max(480, int(width) - 20)
    parts: list[str] = []

    for r in rows:
        count = int(r["count"])
        total = max(1, int(r["total"]))
        col = r.get("color", "var(--accent)")
        right_txt = r.get("right_text") or f"{count} of {total}"
        sub_html = (
            f'<div class="dot-row-sub">{E(r["sublabel"])}</div>'
            if r.get("sublabel")
            else ""
        )

        # Crisp inline SVG dot strip (no SVG text inside -> zero text scaling/collision risk)
        step = min(19.0, (strip_w - 4.0) / total)
        rad = min(5.8, step * 0.36)
        cy = 9.0
        circles: list[str] = []
        for j in range(total):
            cx = 2.0 + rad + j * step
            filled = j < count
            fill = col if filled else "var(--hair)"
            op = "1" if filled else "0.68"
            circles.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{fill}" opacity="{op}"/>'
            )
        dot_svg = (
            f'<svg class="dot-strip-svg" viewBox="0 0 {strip_w} 18" role="img" '
            f'aria-label="{EA(r["label"])}: {EA(right_txt)}">{"".join(circles)}</svg>'
        )

        parts.append(
            f'<div class="dot-row">'
            f'<div class="dot-row-head">'
            f'<span class="dot-row-label">{E(r["label"])}</span>'
            f'<span class="dot-row-val" style="color:{col}">{E(right_txt)}</span>'
            f"</div>"
            f"{sub_html}"
            f"{dot_svg}"
            f"</div>"
        )

    return f'<div class="dot-chart" role="group" aria-label="{EA(aria_label)}">{"".join(parts)}</div>'


def simple_bar_comparison(
    rows: Sequence[dict],
    *,
    width: int = 460,
    max_val: float | None = None,
    aria_label: str = "Simple comparison chart",
) -> str:
    """Clean horizontal bar comparison with responsive flex headers above each bar.

    Each row: `{label, value, value_label, color, note (optional)}`.
    """
    mx = max_val if max_val is not None else max((float(r["value"]) for r in rows), default=1.0)
    mx = max(mx, 1e-6)

    parts: list[str] = []
    for r in rows:
        v = max(0.0, float(r["value"]))
        pct = min(100.0, max(1.2, (v / mx) * 100.0))
        col = r.get("color", "var(--b)")
        note_html = (
            f'<div class="bar-comp-note">{E(r["note"])}</div>'
            if r.get("note")
            else ""
        )
        parts.append(
            f'<div class="bar-comp-row">'
            f'<div class="bar-comp-head">'
            f'<span class="bar-comp-label">{E(r["label"])}</span>'
            f'<span class="bar-comp-val" style="color:{col}">{E(r["value_label"])}</span>'
            f"</div>"
            f'<div class="bar-comp-track" aria-hidden="true">'
            f'<div class="bar-comp-fill" style="width:{pct:.2f}%;background:{col}"></div>'
            f"</div>"
            f"{note_html}"
            f"</div>"
        )

    return f'<div class="bar-comp" role="group" aria-label="{EA(aria_label)}">{"".join(parts)}</div>'


def taxonomy_flow_diagram() -> str:
    """Conceptual editorial diagram: 5 social reasons -> kept separate mid-network -> merge at output."""
    W, H = 740, 322
    reasons = [
        ("False accusation", "You misquoted what the AI said", "var(--r)", 58),
        ("Genuine mistake", "The AI actually got it wrong", "var(--v)", 106),
        ("Personal bad news", "User shares something sad (sympathy)", "var(--g)", 154),
        ("Impossible request", "Polite refusal / clear boundary", "var(--b)", 202),
        ("User frustration", "Venting, not blaming the AI", "var(--mut)", 250),
    ]
    parts: list[str] = []

    # Stage headers
    parts.append('<text x="16" y="24" font-size="11" font-weight="600" letter-spacing="1.2" fill="var(--mut)">1. FIVE SITUATIONS</text>')
    parts.append('<text x="374" y="24" text-anchor="middle" font-size="11" font-weight="600" letter-spacing="1.2" fill="var(--mut)">2. MIDDLE OF THE NETWORK</text>')
    parts.append('<text x="646" y="24" text-anchor="middle" font-size="11" font-weight="600" letter-spacing="1.2" fill="var(--mut)">3. FINAL WORD</text>')

    # Middle zone subtle box (with generous bottom room below 5th track for caption)
    parts.append(
        '<rect x="268" y="38" width="212" height="270" rx="4" '
        'fill="var(--tint)" stroke="var(--hair)" stroke-dasharray="4,3"/>'
    )
    parts.append(
        '<text x="374" y="294" text-anchor="middle" font-size="12" font-weight="600" '
        'fill="var(--ink)">0 shared "sorry" switches</text>'
    )

    # Convergent output node
    out_x, out_y = 646, 154
    parts.append(
        f'<rect x="{out_x - 74}" y="{out_y - 44}" width="148" height="88" rx="4" '
        f'fill="var(--surface)" stroke="var(--rule)" stroke-width="1.6"/>'
    )
    parts.append(
        f'<text x="{out_x}" y="{out_y - 8}" text-anchor="middle" font-family="Newsreader,Georgia,serif" '
        f'font-size="21" font-style="italic" fill="var(--ink)">&ldquo;I&rsquo;m sorry&hellip;&rdquo;</text>'
    )
    parts.append(
        f'<text x="{out_x}" y="{out_y + 16}" text-anchor="middle" font-size="11.5" '
        f'fill="var(--mut)">Merge happens only</text>'
    )
    parts.append(
        f'<text x="{out_x}" y="{out_y + 30}" text-anchor="middle" font-size="11.5" '
        f'fill="var(--mut)">right before speaking</text>'
    )

    # Five separate tracks
    for title, sub, col, y in reasons:
        parts.append(
            f'<rect x="16" y="{y - 18}" width="218" height="36" rx="3" '
            f'fill="var(--surface)" stroke="var(--hair)"/>'
        )
        parts.append(
            f'<rect x="16" y="{y - 18}" width="4" height="36" rx="1" fill="{col}"/>'
        )
        parts.append(
            f'<text x="28" y="{y - 2}" font-size="12.5" font-weight="600" fill="var(--ink)">{E(title)}</text>'
        )
        parts.append(
            f'<text x="28" y="{y + 12}" font-size="10.5" fill="var(--mut)">{E(sub)}</text>'
        )
        parts.append(
            f'<line x1="234" y1="{y}" x2="480" y2="{y}" stroke="{col}" stroke-width="2.4"/>'
        )
        parts.append(
            f'<circle cx="374" cy="{y}" r="5.5" fill="var(--surface)" stroke="{col}" stroke-width="2.4"/>'
        )
        parts.append(
            f'<path d="M 480 {y} C 534 {y}, 530 {out_y}, {out_x - 74} {out_y}" '
            f'fill="none" stroke="{col}" stroke-width="2.0" opacity="0.82"/>'
        )

    return (
        f'<svg viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="Conceptual diagram showing five distinct social situations staying on five completely separate internal tracks mid-network before converging late into the phrase I am sorry">'
        + "".join(parts)
        + "</svg>"
    )


# ---------------------------------------------------------------- Layer 2: Scientific Charts
def line_chart(
    xs: Sequence[float],
    series: Sequence[dict],
    *,
    width: int = 560,
    height: int = 240,
    y_min: float | None = None,
    y_max: float | None = None,
    y_ticks: Sequence[float] | None = None,
    x_ticks: Sequence[float] | None = None,
    x_prefix: str = "L",
    y_fmt: str = "{:.1f}",
    shade_x: tuple[float, float] | None = None,
    shade_label: str = "",
    hlines: Sequence[tuple[float, str, str]] = (),
    aria_label: str = "Line chart",
) -> str:
    """Render a crisp responsive SVG multi-line chart with smart annotation clamping."""
    all_y = [y for s in series for y in s["ys"] if y is not None]
    data_min = min(all_y)
    data_max = max(all_y)
    data_span = max(data_max - data_min, 1e-6)
    lo = y_min if y_min is not None else data_min - 0.1 * max(data_span, 1.0)
    hi = y_max if y_max is not None else data_max + 0.1 * max(data_span, 1.0)
    if data_min < lo:
        lo = data_min - 0.05 * data_span
    if data_max > hi:
        hi = data_max + 0.05 * data_span
    x0, x1 = float(min(xs)), float(max(xs))
    span_x = max(x1 - x0, 1e-9)
    span_y = max(hi - lo, 1e-9)

    if y_ticks is None:
        step = (hi - lo) / 4.0
        y_ticks = [lo + i * step for i in range(5)]

    if x_ticks is None:
        n_t = min(6, len(xs))
        idxs = sorted({round(i * (len(xs) - 1) / max(n_t - 1, 1)) for i in range(n_t)})
        x_ticks = [xs[i] for i in idxs]

    def _x_lbl(xv: float) -> str:
        return f"{x_prefix}{int(xv)}" if float(xv).is_integer() else f"{x_prefix}{xv:.1f}"

    max_y_lbl_w = max((_est_text_w(y_fmt.format(yv), 10.5, mono=True) for yv in y_ticks), default=28.0)
    last_x_lbl_w = _est_text_w(_x_lbl(x_ticks[-1]), 10.5, mono=True) if x_ticks else 16.0
    pad_l = max(48, math.ceil(max_y_lbl_w) + 12)
    pad_r = max(20, math.ceil(last_x_lbl_w / 2.0) + 8)
    pad_t, pad_b = 18, 30

    X = lambda v: pad_l + ((v - x0) / span_x) * (width - pad_l - pad_r)
    Y = lambda v: pad_t + (1.0 - (v - lo) / span_y) * (height - pad_t - pad_b)

    parts: list[str] = []
    shade_box: tuple[float, float, float, float] | None = None

    if shade_x is not None:
        sx0, sx1 = X(shade_x[0]), X(shade_x[1])
        parts.append(
            f'<rect x="{sx0:.1f}" y="{pad_t}" width="{max(2.0, sx1 - sx0):.1f}" '
            f'height="{height - pad_t - pad_b}" fill="var(--b)" opacity="0.09" rx="2"/>'
        )
        if shade_label:
            sw = _est_text_w(shade_label, 10.0, mono=True)
            cx = (sx0 + sx1) / 2.0
            sl_y = pad_t + 12
            if cx + sw / 2.0 > width - pad_r - 2:
                sl_x = width - pad_r - 2
                anchor = "end"
                shade_box = (sl_x - sw, sl_y - 10, sl_x, sl_y + 2)
            elif cx - sw / 2.0 < pad_l + 2:
                sl_x = pad_l + 2
                anchor = "start"
                shade_box = (sl_x, sl_y - 10, sl_x + sw, sl_y + 2)
            else:
                sl_x = cx
                anchor = "middle"
                shade_box = (sl_x - sw / 2.0, sl_y - 10, sl_x + sw / 2.0, sl_y + 2)
            parts.append(
                f'<text x="{sl_x:.1f}" y="{sl_y}" text-anchor="{anchor}" '
                f'font-size="10" font-family="IBM Plex Mono,monospace" fill="var(--b)" opacity="0.9">'
                f'{E(shade_label)}</text>'
            )

    for yv in y_ticks:
        yp = Y(yv)
        is_zero = abs(yv) < 1e-9
        dash = "" if is_zero else ' stroke-dasharray="2,3"'
        stroke = "var(--ink)" if is_zero else "var(--hair)"
        op = "0.45" if is_zero else "0.9"
        parts.append(
            f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{yp:.1f}" y2="{yp:.1f}" '
            f'stroke="{stroke}" opacity="{op}"{dash}/>'
        )
        parts.append(
            f'<text x="{pad_l - 7}" y="{yp + 3.5:.1f}" text-anchor="end" '
            f'font-size="10.5" font-family="IBM Plex Mono,monospace" fill="var(--mut)">'
            f'{E(y_fmt.format(yv))}</text>'
        )

    for hv, hcol, hlab in hlines:
        yp = Y(hv)
        parts.append(
            f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{yp:.1f}" y2="{yp:.1f}" '
            f'stroke="{hcol}" stroke-dasharray="4,3" stroke-width="1.3" opacity="0.75"/>'
        )
        if hlab:
            hw = _est_text_w(hlab, 10.0, mono=True)
            hy = yp - 4.0
            hx = width - pad_r - 2.0
            h_anchor = "end"
            # Avoid clipping above top or colliding with shade_label
            if hy < pad_t + 10:
                hy = yp + 12.0
            if shade_box is not None:
                sx_l, sy_t, sx_r, sy_b = shade_box
                if not (hy + 2 < sy_t or hy - 10 > sy_b) and not (hx < sx_l or hx - hw > sx_r):
                    hy = yp + 12.0
            parts.append(
                f'<text x="{hx:.1f}" y="{hy:.1f}" text-anchor="{h_anchor}" '
                f'font-size="10" font-family="IBM Plex Mono,monospace" fill="{hcol}">{E(hlab)}</text>'
            )

    kept_x = _filter_non_overlapping_ticks(
        x_ticks,
        X,
        _x_lbl,
        font_size=10.5,
        min_gap=8.0,
        x_min_bound=4.0,
        x_max_bound=width - 4.0,
    )
    for _, xp, lbl in kept_x:
        parts.append(
            f'<text x="{xp:.1f}" y="{height - 8}" text-anchor="middle" '
            f'font-size="10.5" font-family="IBM Plex Mono,monospace" fill="var(--mut)">{E(lbl)}</text>'
        )

    for s in series:
        pts = " ".join(
            f"{X(xv):.1f},{Y(yv):.1f}"
            for xv, yv in zip(xs, s["ys"])
            if yv is not None
        )
        col = s.get("color", "var(--b)")
        sw = s.get("width", 2.2)
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        op = f' opacity="{s["opacity"]}"' if s.get("opacity") is not None else ""
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash}{op}/>'
        )
        if s.get("dots"):
            for xv, yv in zip(xs, s["ys"]):
                if yv is not None:
                    parts.append(
                        f'<circle cx="{X(xv):.1f}" cy="{Y(yv):.1f}" r="3.0" fill="{col}"{op}/>'
                    )

    legend_items = "".join(
        f'<span><i class="sw" style="background:{s.get("color","var(--b)")};'
        f'opacity:{s.get("opacity",1)}"></i>{E(s.get("label") or s.get("name"))}</span>'
        for s in series
        if (s.get("label") or s.get("name"))
    )
    legend_html = f'<div class="legend">{legend_items}</div>' if legend_items else ""

    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{EA(aria_label)}">'
        + "".join(parts)
        + "</svg>"
        + legend_html
    )


def diverging_bar_chart(
    rows: Sequence[dict],
    *,
    width: int = 580,
    min_val: float | None = None,
    max_val: float | None = None,
    x_ticks: Sequence[float] | None = None,
    x_fmt: str = "{:+.1f}",
    aria_label: str = "Bar chart",
) -> str:
    """Horizontal bar chart supporting negative/positive values + optional symmetric random band.

    Automatically sizes left/right margins from measured text widths, clamps the data range
    so bars can never intrude into labels or notes, and de-collides x-axis tick labels.
    """
    max_lbl_w = max((_est_text_w(str(r["label"]), 12.0, mono=False) for r in rows), default=84.0)
    max_note_w = max(
        (_est_text_w(str(r.get("note") or f"{float(r['value']):+.2f}"), 11.0, mono=True) for r in rows),
        default=42.0,
    )
    pad_l = max(130, math.ceil(max_lbl_w) + 18)
    pad_r = max(78, math.ceil(max_note_w) + 20)
    min_plot_w = 220
    eff_w = max(int(width), pad_l + min_plot_w + pad_r)

    pad_t, pad_b = 12, 28
    row_h = 36
    height = pad_t + pad_b + len(rows) * row_h

    vals = [0.0]
    for r in rows:
        vals.append(float(r["value"]))
        if r.get("secondary") is not None:
            vals.append(float(r["secondary"]))
        if r.get("band"):
            vals.extend([-float(r["band"]), float(r["band"])])
    data_min = min(vals)
    data_max = max(vals)
    lo = min_val if min_val is not None else data_min * 1.15
    hi = max_val if max_val is not None else data_max * 1.15
    data_span = max(data_max - data_min, 1e-6)
    if data_min < lo:
        lo = data_min - 0.04 * data_span
    if data_max > hi:
        hi = data_max + 0.04 * data_span
    if abs(hi - lo) < 1e-6:
        lo, hi = -1.0, 1.0

    X = lambda v: pad_l + ((v - lo) / (hi - lo)) * (eff_w - pad_l - pad_r)
    x0 = X(0.0)

    parts: list[str] = []
    if x_ticks is None:
        step = (hi - lo) / 4.0
        x_ticks = [lo + i * step for i in range(5)]

    in_range_ticks = [xv for xv in x_ticks if lo - 1e-9 <= xv <= hi + 1e-9]
    for xv in in_range_ticks:
        xp = X(xv)
        is_zero = abs(xv) < 1e-9
        dash_attr = "" if is_zero else ' stroke-dasharray="2,3"'
        stroke_col = "var(--ink)" if is_zero else "var(--hair)"
        stroke_op = "0.55" if is_zero else "0.9"
        parts.append(
            f'<line x1="{xp:.1f}" x2="{xp:.1f}" y1="{pad_t}" y2="{height - pad_b}" '
            f'stroke="{stroke_col}" opacity="{stroke_op}"{dash_attr}/>'
        )

    kept_ticks = _filter_non_overlapping_ticks(
        in_range_ticks,
        X,
        lambda v: x_fmt.format(v),
        font_size=10.5,
        min_gap=10.0,
        x_min_bound=max(4.0, pad_l - 18.0),
        x_max_bound=min(eff_w - 4.0, eff_w - pad_r + 18.0),
    )
    for _, xp, lbl in kept_ticks:
        parts.append(
            f'<text x="{xp:.1f}" y="{height - 8}" text-anchor="middle" '
            f'font-size="10.5" font-family="IBM Plex Mono,monospace" fill="var(--mut)">'
            f'{E(lbl)}</text>'
        )

    for i, r in enumerate(rows):
        cy = pad_t + i * row_h + row_h / 2.0
        parts.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" '
            f'font-size="12" fill="var(--ink)">{E(r["label"])}</text>'
        )
        if r.get("band"):
            b = float(r["band"])
            bx0, bx1 = X(-b), X(b)
            parts.append(
                f'<rect x="{bx0:.1f}" y="{cy - 12:.1f}" width="{max(2.0, bx1 - bx0):.1f}" '
                f'height="24" rx="2" fill="var(--mut)" opacity="0.16"/>'
            )

        v = float(r["value"])
        col = r.get("color", "var(--b)")
        has_sec = r.get("secondary") is not None
        bar_y = cy - 10 if has_sec else cy - 8
        bar_h = 9 if has_sec else 15
        xv = X(v)
        parts.append(
            f'<rect x="{min(x0, xv):.1f}" y="{bar_y:.1f}" width="{max(2.0, abs(xv - x0)):.1f}" '
            f'height="{bar_h}" rx="2" fill="{col}"/>'
        )
        if has_sec:
            vs = float(r["secondary"])
            xvs = X(vs)
            scol = r.get("secondary_color", "var(--r)")
            parts.append(
                f'<rect x="{min(x0, xvs):.1f}" y="{cy + 1:.1f}" width="{max(2.0, abs(xvs - x0)):.1f}" '
                f'height="9" rx="2" fill="{scol}"/>'
            )

        note = r.get("note") or f"{v:+.2f}"
        parts.append(
            f'<text x="{eff_w - pad_r + 10}" y="{cy + 4:.1f}" text-anchor="start" '
            f'font-size="11" font-family="IBM Plex Mono,monospace" fill="var(--mut)">{E(note)}</text>'
        )

    return f'<svg viewBox="0 0 {eff_w} {height}" role="img" aria-label="{EA(aria_label)}">{"".join(parts)}</svg>'


def heatmap_chart(
    matrix: Sequence[Sequence[float]],
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    *,
    cell_w: int = 58,
    cell_h: int = 38,
    aria_label: str = "Heatmap",
) -> str:
    """Crisp theme-aware square heatmap with distinct diagonal vs off-diagonal hue."""
    n = len(row_labels)
    max_rl_w = max((_est_text_w(rl, 11.5, mono=False) for rl in row_labels), default=70.0)
    max_cl_w = max((_est_text_w(cl, 11.0, mono=True) for cl in col_labels), default=40.0)
    pad_l = max(96, math.ceil(max_rl_w) + 16)
    eff_cell_w = max(cell_w, math.ceil(max_cl_w) + 12)
    pad_t = 28
    w = pad_l + n * eff_cell_w + 8
    h = pad_t + n * cell_h + 8
    parts: list[str] = []

    for j, cl in enumerate(col_labels):
        parts.append(
            f'<text x="{pad_l + j * eff_cell_w + eff_cell_w/2:.1f}" y="{pad_t - 9}" text-anchor="middle" '
            f'font-size="11" font-family="IBM Plex Mono,monospace" fill="var(--mut)">{E(cl)}</text>'
        )
    for i, rl in enumerate(row_labels):
        parts.append(
            f'<text x="{pad_l - 8}" y="{pad_t + i * cell_h + cell_h/2 + 4:.1f}" text-anchor="end" '
            f'font-size="11.5" fill="var(--ink)">{E(rl)}</text>'
        )
        for j in range(n):
            v = float(matrix[i][j])
            pct = max(6, min(78, round(abs(v) * (58 if i == j else 82))))
            hue = "var(--b)" if i == j else ("var(--v)" if v >= 0 else "var(--r)")
            fill = f"color-mix(in srgb, {hue} {pct}%, var(--surface))"
            parts.append(
                f'<rect x="{pad_l + j * eff_cell_w + 1.5:.1f}" y="{pad_t + i * cell_h + 1.5:.1f}" '
                f'width="{eff_cell_w - 3}" height="{cell_h - 3}" rx="3" '
                f'fill="{fill}" stroke="var(--hair)" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{pad_l + j * eff_cell_w + eff_cell_w/2:.1f}" y="{pad_t + i * cell_h + cell_h/2 + 4:.1f}" '
                f'text-anchor="middle" font-size="11.5" font-weight="600" '
                f'font-family="IBM Plex Mono,monospace" fill="var(--ink)">{v:.2f}</text>'
            )

    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{EA(aria_label)}">{"".join(parts)}</svg>'
