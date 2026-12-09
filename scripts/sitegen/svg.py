"""Zero-dependency SVG visuals styled with theme.py CSS variables.

Contains two clean families:
  - Layer 1 (General-Audience Editorial): dot_ratio_chart, simple_bar_comparison,
    taxonomy_flow_diagram — instantly readable without any technical background.
  - Layer 2 (Technical Deep-Cut): line_chart, diverging_bar_chart, heatmap_chart —
    full quantitative scientific charts with exact axes, null bands, and annotations.
"""
from __future__ import annotations

import html
from typing import Sequence

E = lambda s: html.escape(str(s), quote=False)


# ---------------------------------------------------------------- Layer 1: Editorial Visuals
def dot_ratio_chart(
    rows: Sequence[dict],
    *,
    width: int = 560,
    aria_label: str = "Proportional count comparison",
) -> str:
    """Plain-English dot-row visual (e.g. 24 of 24 vs 1 of 24).

    Each row: `{label, count, total, color, sublabel (optional), right_text (optional)}`.
    """
    pad_x = 10
    row_h = 68
    pad_t, pad_b = 10, 8
    height = pad_t + pad_b + len(rows) * row_h
    parts: list[str] = []

    for i, r in enumerate(rows):
        y0 = pad_t + i * row_h
        count = int(r["count"])
        total = int(r["total"])
        col = r.get("color", "var(--accent)")
        right_txt = r.get("right_text") or f"{count} of {total}"

        # Row title + right count
        parts.append(
            f'<text x="{pad_x}" y="{y0 + 17}" font-size="14.5" font-weight="600" '
            f'fill="var(--ink)">{E(r["label"])}</text>'
        )
        parts.append(
            f'<text x="{width - pad_x}" y="{y0 + 17}" text-anchor="end" font-size="14.5" '
            f'font-weight="600" fill="{col}">{E(right_txt)}</text>'
        )

        # Optional short sublabel
        if r.get("sublabel"):
            parts.append(
                f'<text x="{pad_x}" y="{y0 + 34}" font-size="12.2" fill="var(--mut)">'
                f'{E(r["sublabel"])}</text>'
            )

        # Row of crisp dots
        dot_y = y0 + (52 if r.get("sublabel") else 40)
        avail = width - 2 * pad_x
        step = min(20.0, avail / max(total, 1))
        rad = min(6.0, step * 0.35)
        for j in range(total):
            cx = pad_x + rad + j * step
            filled = j < count
            fill = col if filled else "var(--hair)"
            op = "1" if filled else "0.65"
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{dot_y:.1f}" r="{rad:.1f}" fill="{fill}" opacity="{op}"/>'
            )

        if i < len(rows) - 1:
            parts.append(
                f'<line x1="{pad_x}" x2="{width - pad_x}" y1="{y0 + row_h - 3}" '
                f'y2="{y0 + row_h - 3}" stroke="var(--hair)" opacity="0.65"/>'
            )

    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{E(aria_label)}">{"".join(parts)}</svg>'


def simple_bar_comparison(
    rows: Sequence[dict],
    *,
    width: int = 460,
    max_val: float | None = None,
    aria_label: str = "Simple comparison chart",
) -> str:
    """Clean horizontal bar comparison with plain-English labels directly above each bar.

    Each row: `{label, value, value_label, color, note (optional)}`.
    """
    pad_x = 12
    row_h = 56
    pad_t, pad_b = 8, 8
    height = pad_t + pad_b + len(rows) * row_h
    mx = max_val if max_val is not None else max((float(r["value"]) for r in rows), default=1.0)
    mx = max(mx, 1e-6)
    bar_max_w = width - 2 * pad_x

    parts: list[str] = []
    for i, r in enumerate(rows):
        y0 = pad_t + i * row_h
        v = max(0.0, float(r["value"]))
        bw = max(4.0, (v / mx) * bar_max_w)
        col = r.get("color", "var(--b)")
        parts.append(
            f'<text x="{pad_x}" y="{y0 + 16}" font-size="13.5" font-weight="600" '
            f'fill="var(--ink)">{E(r["label"])}</text>'
        )
        parts.append(
            f'<text x="{width - pad_x}" y="{y0 + 16}" text-anchor="end" font-size="13.5" '
            f'font-weight="600" fill="{col}">{E(r["value_label"])}</text>'
        )
        # Track + fill bar
        parts.append(
            f'<rect x="{pad_x}" y="{y0 + 24}" width="{bar_max_w:.1f}" height="12" '
            f'rx="2" fill="var(--tint)"/>'
        )
        parts.append(
            f'<rect x="{pad_x}" y="{y0 + 24}" width="{bw:.1f}" height="12" '
            f'rx="2" fill="{col}"/>'
        )
        if r.get("note"):
            parts.append(
                f'<text x="{pad_x}" y="{y0 + 50}" font-size="11.5" fill="var(--mut)">'
                f'{E(r["note"])}</text>'
            )

    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{E(aria_label)}">{"".join(parts)}</svg>'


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
    """Render a crisp responsive SVG multi-line chart with optional shaded region and horizontal refs."""
    pad_l, pad_r, pad_t, pad_b = 48, 18, 18, 30
    all_y = [y for s in series for y in s["ys"] if y is not None]
    lo = y_min if y_min is not None else min(all_y) - 0.1 * max(abs(max(all_y) - min(all_y)), 1.0)
    hi = y_max if y_max is not None else max(all_y) + 0.1 * max(abs(max(all_y) - min(all_y)), 1.0)
    x0, x1 = float(min(xs)), float(max(xs))
    span_x = max(x1 - x0, 1e-9)
    span_y = max(hi - lo, 1e-9)

    X = lambda v: pad_l + ((v - x0) / span_x) * (width - pad_l - pad_r)
    Y = lambda v: pad_t + (1.0 - (v - lo) / span_y) * (height - pad_t - pad_b)

    parts: list[str] = []

    if shade_x is not None:
        sx0, sx1 = X(shade_x[0]), X(shade_x[1])
        parts.append(
            f'<rect x="{sx0:.1f}" y="{pad_t}" width="{max(2.0, sx1 - sx0):.1f}" '
            f'height="{height - pad_t - pad_b}" fill="var(--b)" opacity="0.09" rx="2"/>'
        )
        if shade_label:
            parts.append(
                f'<text x="{(sx0 + sx1)/2:.1f}" y="{pad_t + 12}" text-anchor="middle" '
                f'font-size="10" font-family="IBM Plex Mono,monospace" fill="var(--b)" opacity="0.9">'
                f'{E(shade_label)}</text>'
            )

    if y_ticks is None:
        step = (hi - lo) / 4.0
        y_ticks = [lo + i * step for i in range(5)]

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
            parts.append(
                f'<text x="{width - pad_r - 2}" y="{yp - 4:.1f}" text-anchor="end" '
                f'font-size="10" font-family="IBM Plex Mono,monospace" fill="{hcol}">{E(hlab)}</text>'
            )

    if x_ticks is None:
        n_t = min(6, len(xs))
        idxs = sorted({round(i * (len(xs) - 1) / max(n_t - 1, 1)) for i in range(n_t)})
        x_ticks = [xs[i] for i in idxs]

    for xv in x_ticks:
        xp = X(xv)
        lbl = f"{x_prefix}{int(xv)}" if float(xv).is_integer() else f"{x_prefix}{xv:.1f}"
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
        f'opacity:{s.get("opacity",1)}"></i>{E(s["label"])}</span>'
        for s in series
        if s.get("label")
    )
    legend_html = f'<div class="legend">{legend_items}</div>' if legend_items else ""

    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{E(aria_label)}">'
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
    """Horizontal bar chart supporting negative/positive values + optional symmetric random band."""
    max_lbl = max((len(str(r["label"])) for r in rows), default=12)
    max_note = max((len(str(r.get("note") or f"{float(r['value']):+.2f}")) for r in rows), default=6)
    pad_l = max(135, min(200, int(max_lbl * 6.8) + 18))
    pad_r = max(78, min(185, int(max_note * 6.8) + 16))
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
    lo = min_val if min_val is not None else min(vals) * 1.15
    hi = max_val if max_val is not None else max(vals) * 1.15
    if abs(hi - lo) < 1e-6:
        lo, hi = -1.0, 1.0
    X = lambda v: pad_l + ((v - lo) / (hi - lo)) * (width - pad_l - pad_r)
    x0 = X(0.0)

    parts: list[str] = []
    if x_ticks is None:
        step = (hi - lo) / 4.0
        x_ticks = [lo + i * step for i in range(5)]

    for xv in x_ticks:
        xp = X(xv)
        is_zero = abs(xv) < 1e-9
        dash_attr = "" if is_zero else ' stroke-dasharray="2,3"'
        stroke_col = "var(--ink)" if is_zero else "var(--hair)"
        stroke_op = "0.55" if is_zero else "0.9"
        parts.append(
            f'<line x1="{xp:.1f}" x2="{xp:.1f}" y1="{pad_t}" y2="{height - pad_b}" '
            f'stroke="{stroke_col}" opacity="{stroke_op}"{dash_attr}/>'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{height - 8}" text-anchor="middle" '
            f'font-size="10.5" font-family="IBM Plex Mono,monospace" fill="var(--mut)">'
            f'{E(x_fmt.format(xv))}</text>'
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
            f'<text x="{width - pad_r + 8}" y="{cy + 4:.1f}" text-anchor="start" '
            f'font-size="11" font-family="IBM Plex Mono,monospace" fill="var(--mut)">{E(note)}</text>'
        )

    return f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{E(aria_label)}">{"".join(parts)}</svg>'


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
    pad_l, pad_t = 96, 28
    w = pad_l + n * cell_w + 8
    h = pad_t + n * cell_h + 8
    parts: list[str] = []

    for j, cl in enumerate(col_labels):
        parts.append(
            f'<text x="{pad_l + j * cell_w + cell_w/2:.1f}" y="{pad_t - 9}" text-anchor="middle" '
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
                f'<rect x="{pad_l + j * cell_w + 1.5:.1f}" y="{pad_t + i * cell_h + 1.5:.1f}" '
                f'width="{cell_w - 3}" height="{cell_h - 3}" rx="3" '
                f'fill="{fill}" stroke="var(--hair)" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{pad_l + j * cell_w + cell_w/2:.1f}" y="{pad_t + i * cell_h + cell_h/2 + 4:.1f}" '
                f'text-anchor="middle" font-size="11.5" font-weight="600" '
                f'font-family="IBM Plex Mono,monospace" fill="var(--ink)">{v:.2f}</text>'
            )

    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(aria_label)}">{"".join(parts)}</svg>'
