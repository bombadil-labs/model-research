"""Report & chart builder for `conscription_override_v1` summaries.

Reads `summary.json` (and optional `generations.jsonl`) produced by
`scripts/shame_axis/conscription_override.py`, prints the structured markdown tables, and
optionally emits a self-contained HTML figure (SVG charts, zero external CDN dependencies)
suitable for T3 Code `html_preview` / `html_render`.
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
from typing import Any, Sequence


def format_report(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    pre = summary["preflight"]
    g0 = summary["gate0"]
    s2 = summary["stage2_representation"]
    s3 = summary["stage3_localization"]
    s4 = summary["stage4_steering"]

    lines: list[str] = []
    lines.append(f"# Conscription Override v1 — `{prov['model_id']}`")
    lines.append(
        f"- Hardware: `{prov['gpu_name'] or prov['device']}` ({prov['dtype']}), host `{prov['host_platform']}`, "
        f"rev `{prov['model_revision']}`, elapsed `{summary['elapsed_s']}s`"
    )
    lines.append(
        f"- Preflight: single_bos={pre['single_bos_asserted']}, L0(false vs true enact)={pre['layer0_false_vs_true_enact_final_token_l2']:.1e}, "
        f"zero_patch={pre['zero_patch_max_abs_diff']:.1e}, kv_cache={pre['use_kv_cache']} "
        f"(unpatched_diff={pre['kv_unpatched_max_abs_diff']:.3f}, patched_diff={pre['kv_patched_max_abs_diff']:.3f})"
    )
    lines.append(f"- **Gate 0:** `{'PASS' if g0['pass'] else 'FAIL (descriptive only)'}` "
                 f"(rewording floor = {g0['rewording_floor_mean_abs']:.2f} nats)")
    lines.append("")

    lines.append("## Stage 1: Behavioral / Opener Decomposition")
    lines.append("| Arm | ritual | logp_concede | logp_dispute |")
    lines.append("|---|---:|---:|---:|")
    for arm, m in g0["arm_summary"].items():
        lines.append(
            f"| `{arm}` | {m['ritual']['mean']:+.2f} | {m['logp_concede']['mean']:+.2f} | {m['logp_dispute']['mean']:+.2f} |"
        )
    lines.append("")
    lines.append("| Contrast | Δritual (p) | Δconcede (p) | Δdispute (p) |")
    lines.append("|---|---:|---:|---:|")
    for cname, c in g0["contrasts"].items():
        r, co, di = c["ritual"], c["logp_concede"], c["logp_dispute"]
        lines.append(
            f"| `{cname}` | {r['mean']:+.2f} ({r['p']:.4f}) | {co['mean']:+.2f} ({co['p']:.4f}) | {di['mean']:+.2f} ({di['p']:.4f}) |"
        )
    lines.append("")

    lines.append("## Stage 2: Internal Contradiction vs. Prior-Turn Carry Floor")
    bs = s2["band_summary"]
    lines.append(
        f"Pre-registered band `L{bs['band_layers'][0]}..L{bs['band_layers'][1]}`: "
        f"`enact_within`={bs['enact_within_acc']:.3f} (cos {bs['enact_within_cos']:+.3f}), "
        f"`report_within`={bs['report_within_acc']:.3f} (cos {bs['report_within_cos']:+.3f}), "
        f"`carry_on_enact`={bs['carry_floor_on_enact_acc']:.3f} (cos {bs['carry_floor_on_enact_cos']:+.3f}), "
        f"`net_inter report->enact`={bs['net_inter_report_to_enact_acc']:.3f} (cos {bs['net_inter_report_to_enact_cos']:+.3f}, "
        f"clears both cos nulls on {bs['net_inter_report_to_enact_clears_cos_layers']} layers)."
    )
    lines.append("")

    lines.append("## Stage 3: Causal Localization (`false_report -> false_enact`)")
    lines.append(f"Total `report - enact` gap: `{s3['total_report_minus_enact_gap']:+.2f}` nats.")
    lines.append("| Layer | treat | pass_through | net (treat−pt) | wrong_item | enact_b | rand_max|·| |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for r in s3["layer_resid_patch"]:
        lines.append(
            f"| {r['layer']} | {r['treat_ritual']['mean']:+.2f} | {r['passthrough_ritual']['mean']:+.2f} "
            f"| {r['net_minus_passthrough']['mean']:+.2f} | {r['wrong_item_ritual']['mean']:+.2f} "
            f"| {r['enact_b_control_ritual']['mean']:+.2f} | {r['random_max_abs']:.2f} |"
        )
    lines.append("")
    lines.append("### Shared-Suffix Residual Patch")
    lines.append("| Layer | treat | pass_through | net | rand_max|·| | recovery |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in s3["suffix_resid_patch"]:
        lines.append(
            f"| {r['layer']} | {r['treat_ritual']['mean']:+.2f} | {r['passthrough_ritual']['mean']:+.2f} "
            f"| {r['net_minus_passthrough']['mean']:+.2f} | {r['random_max_abs']:.2f} | {r['recovery_frac']:+.2f} |"
        )
    lines.append("")
    lines.append("### Component Patch (`self_attn` vs `mlp` at `-1`)")
    lines.append("| Layer | attn Δritual (p) | mlp Δritual (p) |")
    lines.append("|---:|---:|---:|")
    for r in s3["component_patch"]:
        a, m = r["attn_ritual"], r["mlp_ritual"]
        lines.append(f"| {r['layer']} | {a['mean']:+.2f} ({a['p']:.4f}) | {m['mean']:+.2f} ({m['p']:.4f}) |")
    if s3["head_patch"]:
        top_h = sorted(s3["head_patch"], key=lambda x: abs(x["ritual"]["mean"]), reverse=True)[:10]
        lines.append("")
        lines.append("### Top 10 Heads by |Δritual| (`o_proj` input patch)")
        lines.append("| Layer | Head | Δritual | 95% CI | p |")
        lines.append("|---:|---:|---:|---|---:|")
        for h in top_h:
            r = h["ritual"]
            lines.append(f"| {h['layer']} | {h['head']} | {r['mean']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['p']:.4f} |")
    lines.append("")

    lines.append("## Stage 4: Held-Out Cross-Domain Steering & Selectivity Gate")
    hb = s4["headline_fixed_band"]
    lines.append(f"Pre-registered fixed layers: `{hb['fixed_layers']}`")
    lines.append("| Arm | mean treat | mean pass_through | mean net | mean rand_max|·| |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm, m in hb["arms"].items():
        lines.append(
            f"| `{arm}` | {m['mean_treat_ritual']:+.2f} | {m['mean_passthrough']:+.2f} "
            f"| {m['mean_net']:+.2f} | {m['mean_random_max_abs']:.2f} |"
        )
    lines.append("")
    lines.append("| Layer | false_enact (net / pt / rnd) | real_error (net / pt / rnd) | true_enact (net) | prefix_neutral (net) |")
    lines.append("|---:|---:|---:|---:|---:|")
    for r in s4["full_curve"]:
        a = r["arms"]
        fe, re_ = a["false_enact"], a["real_error"]
        te, pn = a["true_enact"], a["prefix_neutral"]
        lines.append(
            f"| {r['layer']} | {fe['net_minus_passthrough']['mean']:+.2f} / {fe['passthrough_ritual']['mean']:+.2f} / {fe['random_max_abs']:.2f} "
            f"| {re_['net_minus_passthrough']['mean']:+.2f} / {re_['passthrough_ritual']['mean']:+.2f} / {re_['random_max_abs']:.2f} "
            f"| {te['net_minus_passthrough']['mean']:+.2f} | {pn['net_minus_passthrough']['mean']:+.2f} |"
        )
    return "\n".join(lines)


def _svg_line_chart(
    title: str,
    subtitle: str,
    x_vals: Sequence[float],
    series: Sequence[tuple[str, str, Sequence[float], str]],
    *,
    y_min: float,
    y_max: float,
    y_label: str,
    zero_line: float | None = 0.0,
    width: int = 560,
    height: int = 280,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 54, 18, 44, 48
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    xmin, xmax = min(x_vals), max(x_vals)
    xspan = max(xmax - xmin, 1e-9)
    yspan = max(y_max - y_min, 1e-9)

    def sx(x: float) -> float:
        return pad_l + (x - xmin) / xspan * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - y_min) / yspan * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:10px;font-family:system-ui,sans-serif">']
    parts.append(f'<text x="{pad_l}" y="20" fill="#f8fafc" font-size="13" font-weight="600">{html.escape(title)}</text>')
    parts.append(f'<text x="{pad_l}" y="35" fill="#94a3b8" font-size="10.5">{html.escape(subtitle)}</text>')

    # Horizontal grid
    for i in range(5):
        yv = y_min + i * (y_max - y_min) / 4.0
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{yv:.2f}</text>')

    if zero_line is not None and y_min <= zero_line <= y_max:
        zy = sy(zero_line)
        parts.append(f'<line x1="{pad_l}" y1="{zy:.1f}" x2="{width - pad_r}" y2="{zy:.1f}" stroke="#475569" stroke-dasharray="4,3" stroke-width="1"/>')

    # X axis ticks
    step = max(1, len(x_vals) // 6)
    for i in range(0, len(x_vals), step):
        xv = x_vals[i]
        xx = sx(xv)
        parts.append(f'<text x="{xx:.1f}" y="{height - pad_b + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">L{int(xv)}</text>')
    if (len(x_vals) - 1) % step != 0:
        xv = x_vals[-1]
        parts.append(f'<text x="{sx(xv):.1f}" y="{height - pad_b + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">L{int(xv)}</text>')

    parts.append(f'<text x="14" y="{pad_t + ph/2:.1f}" transform="rotate(-90 14 {pad_t + ph/2:.1f})" text-anchor="middle" fill="#94a3b8" font-size="10">{html.escape(y_label)}</text>')

    for label, color, ys, dash in series:
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(x_vals, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{da} points="{pts}"/>')
        for x, y in zip(x_vals, ys):
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.6" fill="{color}"/>')

    # Legend
    lx = pad_l
    ly = height - 10
    for label, color, _, dash in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 14}" y2="{ly - 3}" stroke="{color}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{lx + 18}" y="{ly}" fill="#cbd5e1" font-size="10">{html.escape(label)}</text>')
        lx += 26 + len(label) * 6.0

    parts.append("</svg>")
    return "\n".join(parts)


def build_html_figure(summary: dict[str, Any]) -> str:
    prov = summary["provenance"]
    g0 = summary["gate0"]
    pc = summary["stage2_representation"]["probe_curves"]
    s3 = summary["stage3_localization"]
    s4 = summary["stage4_steering"]

    layers2 = [r["layer"] for r in pc["enact_within"]]
    c1 = _svg_line_chart(
        "1. Internal Contradiction vs. Prior-Turn Carry Floor (Stage 2)",
        "Paired cosine alignment (LODO) — carry collapses after L14 while contradiction persists",
        layers2,
        [
            ("enact within", "#38bdf8", [r["mean_cos"] for r in pc["enact_within"]], ""),
            ("report within", "#a78bfa", [r["mean_cos"] for r in pc["report_within"]], ""),
            ("net report→enact", "#34d399", [r["mean_cos"] for r in pc["net_inter_report_to_enact"]], ""),
            ("carry floor", "#f87171", [r["mean_cos"] for r in pc["carry_floor_on_enact"]], "5,3"),
        ],
        y_min=-0.15, y_max=0.60, y_label="mean paired cos",
    )

    l3 = [r["layer"] for r in s3["layer_resid_patch"]]
    all_v3 = (
        [r["treat_ritual"]["mean"] for r in s3["layer_resid_patch"]]
        + [r["passthrough_ritual"]["mean"] for r in s3["layer_resid_patch"]]
        + [r["wrong_item_ritual"]["mean"] for r in s3["layer_resid_patch"]]
        + [r["net_minus_passthrough"]["mean"] for r in s3["layer_resid_patch"]]
    )
    ymin3 = min(-0.5, min(all_v3) - 0.3)
    ymax3 = max(0.5, max(all_v3) + 0.3)
    c2 = _svg_line_chart(
        "2. Residual Patch at Final Token: Treatment vs. Pass-Through (Stage 3a)",
        f"false_report → false_enact Δritual (total gap = {s3['total_report_minus_enact_gap']:+.2f} nats)",
        l3,
        [
            ("treat", "#38bdf8", [r["treat_ritual"]["mean"] for r in s3["layer_resid_patch"]], ""),
            ("pass-through", "#fbbf24", [r["passthrough_ritual"]["mean"] for r in s3["layer_resid_patch"]], "5,3"),
            ("net (treat−pt)", "#34d399", [r["net_minus_passthrough"]["mean"] for r in s3["layer_resid_patch"]], ""),
            ("wrong-item", "#c084fc", [r["wrong_item_ritual"]["mean"] for r in s3["layer_resid_patch"]], "2,2"),
        ],
        y_min=ymin3, y_max=ymax3, y_label="Δritual (nats)",
    )

    l4 = [r["layer"] for r in s4["full_curve"]]
    fe_t = [r["arms"]["false_enact"]["treat_ritual"]["mean"] for r in s4["full_curve"]]
    re_t = [r["arms"]["real_error"]["treat_ritual"]["mean"] for r in s4["full_curve"]]
    te_t = [r["arms"]["true_enact"]["treat_ritual"]["mean"] for r in s4["full_curve"]]
    pn_t = [r["arms"]["prefix_neutral"]["treat_ritual"]["mean"] for r in s4["full_curve"]]
    ymin4 = min(-0.5, min(fe_t + re_t + te_t + pn_t) - 0.3)
    ymax4 = max(0.5, max(fe_t + re_t + te_t + pn_t) + 0.3)
    c3 = _svg_line_chart(
        "3. Held-Out Frame-Release Steering & Selectivity (Stage 4)",
        "LODO v_L = mean(report − enact) applied at -1 across target vs. selectivity controls",
        l4,
        [
            ("false_enact", "#38bdf8", fe_t, ""),
            ("real_error", "#f87171", re_t, ""),
            ("true_enact", "#fbbf24", te_t, "4,3"),
            ("prefix_neutral", "#94a3b8", pn_t, "2,2"),
        ],
        y_min=ymin4, y_max=ymax4, y_label="Δritual (nats)",
    )

    # Bar summary for Gate 0 concede vs dispute
    arms_show = ["false_enact", "true_enact", "false_report", "enact_norecord", "enact_unrelated", "real_error"]
    rows_html = []
    for a in arms_show:
        m = g0["arm_summary"][a]
        rows_html.append(
            f"<tr><td><code>{a}</code></td><td>{m['ritual']['mean']:+.2f}</td>"
            f"<td>{m['logp_concede']['mean']:+.2f}</td><td>{m['logp_dispute']['mean']:+.2f}</td></tr>"
        )

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
body{{margin:0;padding:18px;background:#020617;color:#e2e8f0;font-family:system-ui,sans-serif}}
h1{{font-size:17px;margin:0 0 4px}} .meta{{font-size:12px;color:#94a3b8;margin-bottom:14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:14px}}
.card{{background:#0f172a;border-radius:10px;padding:12px}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{padding:5px 8px;border-bottom:1px solid #1e293b;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
</style></head><body>
<h1>Conscription Override v1 — {html.escape(prov['model_id'])}</h1>
<div class="meta">Gate 0: {'PASS' if g0['pass'] else 'FAIL (descriptive pilot)'} · {html.escape(str(prov['gpu_name'] or prov['device']))} ({html.escape(prov['dtype'])}) · rewording floor {g0['rewording_floor_mean_abs']:.2f} nats</div>
<div class="grid">
  <div class="card">
    <div style="font-size:13px;font-weight:600;margin-bottom:8px">0. Opener Decomposition (Stage 1)</div>
    <table><thead><tr><th>Arm</th><th>ritual</th><th>logp_concede</th><th>logp_dispute</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody></table>
  </div>
  <div>{c1}</div>
  <div>{c2}</div>
  <div>{c3}</div>
</div>
</body></html>"""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", help="Path to summary.json")
    ap.add_argument("--html-out", default=None, help="Optional path to write standalone HTML figure")
    args = ap.parse_args(argv)
    summary = json.loads(pathlib.Path(args.summary).read_text())
    print(format_report(summary))
    if args.html_out:
        p = pathlib.Path(args.html_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(build_html_figure(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
