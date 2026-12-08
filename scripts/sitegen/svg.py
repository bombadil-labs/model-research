"""Reusable zero-dependency SVG chart primitives styled with theme.py CSS variables."""
from __future__ import annotations

import html
from typing import Sequence

E = lambda s: html.escape(str(s), quote=False)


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
    pad_l, pad_r, pad_t, pad_b = 46, 18, 18, 30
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
            f'height="{height - pad_t - pad_b}" fill="var(--v)" opacity="0.09" rx="3"/>'
        )
        if shade_label:
            parts.append(
                f'<text x="{(sx0 + sx1)/2:.1f}" y="{pad_t + 12}" text-anchor="middle" '
                f'font-size="10" font-family="IBM Plex Mono,monospace" fill="var(--v)" opacity="0.85">'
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
        op = "0.4" if is_zero else "0.9"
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
            f'stroke="{hcol}" stroke-dasharray="4,3" stroke-width="1.4" opacity="0.75"/>'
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
        col = s.get("color", "var(--v)")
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
                        f'<circle cx="{X(xv):.1f}" cy="{Y(yv):.1f}" r="3.2" fill="{col}"{op}/>'
                    )

    legend_items = "".join(
        f'<span><i class="sw" style="background:{s.get("color","var(--v)")};'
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
    width: int = 560,
    min_val: float | None = None,
    max_val: float | None = None,
    x_ticks: Sequence[float] | None = None,
    x_fmt: str = "{:+.1f}",
    aria_label: str = "Bar chart",
) -> str:
    """Horizontal bar chart supporting negative/positive values + optional symmetric random band.

    Each row: `{label, value, color, note (optional), band (optional +/- half-width), secondary (optional), secondary_color (optional)}`.
    """
    max_lbl = max((len(str(r["label"])) for r in rows), default=12)
    max_note = max((len(str(r.get("note") or f"{float(r['value']):+.2f}")) for r in rows), default=6)
    pad_l = max(135, min(200, int(max_lbl * 6.8) + 18))
    pad_r = max(72, min(175, int(max_note * 6.8) + 16))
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
            f'font-size="12.5" fill="var(--ink)">{E(r["label"])}</text>'
        )
        if r.get("band"):
            b = float(r["band"])
            bx0, bx1 = X(-b), X(b)
            parts.append(
                f'<rect x="{bx0:.1f}" y="{cy - 12:.1f}" width="{max(2.0, bx1 - bx0):.1f}" '
                f'height="24" rx="4" fill="var(--mut)" opacity="0.16"/>'
            )

        v = float(r["value"])
        col = r.get("color", "var(--v)")
        has_sec = r.get("secondary") is not None
        bar_y = cy - 10 if has_sec else cy - 8
        bar_h = 9 if has_sec else 16
        xv = X(v)
        parts.append(
            f'<rect x="{min(x0, xv):.1f}" y="{bar_y:.1f}" width="{max(2.0, abs(xv - x0)):.1f}" '
            f'height="{bar_h}" rx="3" fill="{col}"/>'
        )
        if has_sec:
            vs = float(r["secondary"])
            xvs = X(vs)
            scol = r.get("secondary_color", "var(--r)")
            parts.append(
                f'<rect x="{min(x0, xvs):.1f}" y="{cy + 1:.1f}" width="{max(2.0, abs(xvs - x0)):.1f}" '
                f'height="9" rx="3" fill="{scol}"/>'
            )

        note = r.get("note") or f"{v:+.2f}"
        parts.append(
            f'<text x="{width - pad_r + 8}" y="{cy + 4:.1f}" text-anchor="start" '
            f'font-size="11.5" font-family="IBM Plex Mono,monospace" fill="var(--mut)">{E(note)}</text>'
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
            pct = max(6, min(86, round(abs(v) * (62 if i == j else 88))))
            hue = "var(--b)" if i == j else ("var(--v)" if v >= 0 else "var(--r)")
            fill = f"color-mix(in srgb, {hue} {pct}%, var(--card))"
            parts.append(
                f'<rect x="{pad_l + j * cell_w + 1.5:.1f}" y="{pad_t + i * cell_h + 1.5:.1f}" '
                f'width="{cell_w - 3}" height="{cell_h - 3}" rx="5" '
                f'fill="{fill}" stroke="var(--hair)" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{pad_l + j * cell_w + cell_w/2:.1f}" y="{pad_t + i * cell_h + cell_h/2 + 4:.1f}" '
                f'text-anchor="middle" font-size="11.5" font-weight="600" '
                f'font-family="IBM Plex Mono,monospace" fill="var(--ink)">{v:.2f}</text>'
            )

    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(aria_label)}">{"".join(parts)}</svg>'
