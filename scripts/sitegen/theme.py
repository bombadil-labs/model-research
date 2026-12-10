"""Editorial publication design system for model-research GitHub Pages.

A warm, print-inspired science publication aesthetic:
  - Warm off-white paper (#faf8f4) & deep editorial ink (#171614) by default
  - Restrained editorial accents (terracotta, ink-blue, forest green, warm ochre, plum)
  - Editorial serif headlines (Newsreader) paired with crisp humanist sans (IBM Plex Sans)
    and tabular monospace (IBM Plex Mono) reserved for technical data & ledgers
  - Distinct visual grammar for:
      1. General-audience Essays / Completed Studies
      2. Ongoing Scaling Studies (amber field-dispatch framing + stage ladder)
      3. Technical Deep-Cut monographs (crisp scientific figures, tables, provenance)
      4. Raw Data & Claims Ledgers (archival tabular register)
  - Opt-in dark mode toggle persisted in localStorage.
"""
from __future__ import annotations

SEED = "editorial-print-v2"

CSS = """@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --paper: #faf8f4;
  --surface: #ffffff;
  --card: #ffffff;
  --tint: #f2ede4;
  --tint-warm: #f7efe0;
  --ink: #171614;
  --ink-soft: #2e2c28;
  --mut: #625c53;
  --hair: #e2dacd;
  --rule: #171614;
  /* Restrained editorial palette (high contrast on #faf8f4) */
  --accent: #b33a2b;   /* terracotta / vermilion editorial primary */
  --r: #b33a2b;        /* contrast / false accusation / alert */
  --b: #23587a;        /* ink-blue / dispute / technical primary */
  --g: #26664c;        /* forest green / sympathy / preserved */
  --v: #58478c;        /* deep plum-indigo / 4th technical series */
  --amber: #9b6110;    /* ochre / ongoing scaling study */
}

:root[data-theme="dark"] {
  --paper: #151412;
  --surface: #1d1b18;
  --card: #1d1b18;
  --tint: #24211d;
  --tint-warm: #292218;
  --ink: #f0ece4;
  --ink-soft: #d7d1c6;
  --mut: #a39b8f;
  --hair: #312d27;
  --rule: #4c463d;
  --accent: #e06d5b;
  --r: #e06d5b;
  --b: #5ca2cf;
  --g: #57b08b;
  --v: #9886d6;
  --amber: #dba24a;
}

* { box-sizing: border-box; }

html { scroll-behavior: smooth; }

body{margin:0;
  background: var(--paper);
  color: var(--ink);
  font-family: 'IBM Plex Sans', ui-sans-serif, -apple-system, BlinkMacSystemFont, sans-serif;
  font-size: 16.5px;
  line-height: 1.68;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}

a {
  color: var(--b);
  text-decoration-thickness: 1px;
  text-underline-offset: 3px;
}
a:hover { color: var(--accent); }

.d {
  font-family: 'Newsreader', Georgia, 'Times New Roman', serif;
  font-weight: 400;
  font-optical-sizing: auto;
}
.m {
  font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace;
  font-variant-numeric: tabular-nums;
}

/* Containers */
.wrap {
  max-width: 1120px;
  margin: 0 auto;
  padding: 0 clamp(20px, 5vw, 56px);
}
.reading {
  max-width: 68ch;
}
.reading-center {
  max-width: 68ch;
  margin-left: auto;
  margin-right: auto;
}

/* Skip link */
.skip {
  position: absolute;
  left: -9999px;
}
.skip:focus {
  left: 12px;
  top: 12px;
  background: var(--surface);
  color: var(--ink);
  padding: 8px 12px;
  border: 1px solid var(--rule);
  z-index: 20;
}

/* Masthead / Navigation */
.masthead-wrap {
  border-bottom: 1px solid var(--hair);
  background: var(--paper);
}
.chrome {
  display: flex;
  align-items: baseline;
  gap: 18px;
  padding: 18px 0;
  font-size: 13.5px;
  flex-wrap: wrap;
}
.brand {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 20px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--ink);
  text-decoration: none;
}
.brand:hover { color: var(--accent); }
.crumb-sep { color: var(--hair); }
.crumb-here {
  font-size: 12.5px;
  color: var(--mut);
  font-weight: 500;
}
.nav-spacer { flex-grow: 1; }
.nav-group {
  display: inline-flex;
  align-items: baseline;
  gap: 16px;
  flex-wrap: wrap;
}
.nav-divider {
  color: var(--hair);
  user-select: none;
}
@media (max-width: 640px) {
  .nav-divider { display: none; }
}
.nav-label {
  font-size: 11px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--mut);
  font-weight: 600;
}
.chrome a {
  text-decoration: none;
  color: var(--mut);
  font-weight: 500;
}
.chrome a:hover { color: var(--ink); }
.chrome a.nav-active {
  color: var(--ink);
  border-bottom: 1.5px solid var(--accent);
  padding-bottom: 2px;
}
.theme-btn {
  background: transparent;
  border: 1px solid var(--hair);
  color: var(--mut);
  border-radius: 4px;
  padding: 3px 9px;
  font-family: inherit;
  font-size: 12px;
  cursor: pointer;
  transition: border-color 0.15s, color 0.15s;
}
.theme-btn:hover {
  border-color: var(--ink);
  color: var(--ink);
}

/* Kickers & editorial labels */
.kicker {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 11px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  font-weight: 600;
  color: var(--accent);
}
.kicker::before {
  content: "";
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: currentColor;
}
.kicker-scaling { color: var(--amber); }
.kicker-scaling::before { border-radius: 1px; }
.kicker-tech {
  color: var(--b);
  font-family: 'IBM Plex Mono', monospace;
  letter-spacing: 0.1em;
}
.kicker-tech::before { border-radius: 0; width: 10px; height: 2px; }
.kicker-ledger {
  color: var(--mut);
  font-family: 'IBM Plex Mono', monospace;
  letter-spacing: 0.1em;
}
.kicker-ledger::before { display: none; }

/* Lightweight topic & stage tags (flat Lab Notebook taxonomy) */
.tag-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
}
.topic-tag {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 3px;
  font-size: 11px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  font-weight: 600;
  color: var(--ink-soft);
  background: var(--tint);
  border: 1px solid var(--hair);
  white-space: nowrap;
}
.stage-tag {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 3px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 10.5px;
  font-weight: 500;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  white-space: nowrap;
}
.stage-tag::before {
  content: "";
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}
.stage-essay {
  color: var(--accent);
  background: color-mix(in srgb, var(--accent) 9%, var(--surface));
  border: 1px solid color-mix(in srgb, var(--accent) 28%, transparent);
}
.stage-scaling {
  color: var(--amber);
  background: color-mix(in srgb, var(--amber) 11%, var(--surface));
  border: 1px solid color-mix(in srgb, var(--amber) 32%, transparent);
}
.stage-scaling::before { border-radius: 1px; }

/* Elevated Model Circuit Catalog strip on front page */
.model-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-top: 20px;
}
@media (max-width: 960px) {
  .model-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .model-strip { grid-template-columns: 1fr; }
}
.model-tile {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
  padding: 16px 18px;
  background: var(--surface);
  border: 1px solid var(--hair);
  border-top: 2.5px solid var(--b);
  text-decoration: none;
  color: inherit;
  transition: border-color 0.15s, transform 0.15s;
}
.model-tile:hover {
  border-color: var(--b);
  transform: translateY(-1px);
}
.model-tile-name {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 20px;
  font-weight: 500;
  line-height: 1.18;
  color: var(--ink);
  margin: 0;
}
.model-tile:hover .model-tile-name { color: var(--b); }
.model-tile-family {
  font-size: 12.5px;
  line-height: 1.4;
  color: var(--mut);
  margin-top: 3px;
}
.model-tile-counts {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  padding-top: 10px;
  border-top: 1px solid var(--hair);
  font-family: 'IBM Plex Mono', monospace;
  font-size: 11px;
  color: var(--mut);
}
.model-tile-total {
  font-weight: 600;
  color: var(--ink);
}
.notebook-note {
  margin-top: 24px;
  padding: 14px 18px;
  background: var(--tint);
  border-left: 3px solid var(--hair);
  font-size: 14px;
  line-height: 1.58;
  color: var(--mut);
  max-width: 76ch;
}
.notebook-note strong { color: var(--ink); }
.ledger-provenance {
  margin-top: 14px;
  padding: 12px 16px;
  background: var(--tint);
  border-left: 3px solid var(--mut);
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--ink-soft);
  max-width: 74ch;
}
.ledger-hist {
  font-size: 12px;
  line-height: 1.45;
  color: var(--mut);
  font-style: italic;
  margin-top: 4px;
}

.lab {
  font-size: 11px;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: var(--mut);
  font-weight: 600;
}

/* Editorial bands & section rules */
.band {
  border-top: 1px solid var(--hair);
  padding: clamp(32px, 5vw, 60px) 0;
}
.band-heavy {
  border-top: 2px solid var(--rule);
  padding: clamp(34px, 5vw, 60px) 0;
}
.band-tint {
  background: var(--tint);
  border-top: 1px solid var(--hair);
  border-bottom: 1px solid var(--hair);
  padding: clamp(32px, 5vw, 56px) 0;
}
.band > .wrap > *:last-child { margin-bottom: 0; }

/* Headlines */
h1.pub-hero {
  margin: 14px 0 18px;
  font-size: clamp(36px, 5.2vw, 60px);
  line-height: 1.07;
  letter-spacing: -0.02em;
  max-width: 20ch;
}
h1.story-title {
  margin: 12px 0 16px;
  font-size: clamp(34px, 4.6vw, 54px);
  line-height: 1.08;
  letter-spacing: -0.02em;
  max-width: 22ch;
}
h1.tech-title {
  margin: 10px 0 12px;
  font-size: clamp(28px, 3.6vw, 42px);
  line-height: 1.14;
  letter-spacing: -0.015em;
  max-width: 28ch;
}
h1.q {
  margin: 10px 0 14px;
  font-size: clamp(26px, 3.2vw, 40px);
  line-height: 1.14;
  max-width: 32ch;
}
h2.sec-head {
  margin: 8px 0 16px;
  font-size: clamp(24px, 2.8vw, 34px);
  line-height: 1.16;
  letter-spacing: -0.01em;
}
h2.s {
  margin: 8px 0 14px;
  font-size: clamp(22px, 2.5vw, 31px);
  line-height: 1.18;
}
h3.sub {
  margin: 0 0 8px;
  font-size: 17px;
  font-weight: 600;
  color: var(--ink);
}
.deck {
  margin: 0;
  max-width: 62ch;
  font-size: clamp(17px, 1.8vw, 19.5px);
  line-height: 1.56;
  color: var(--mut);
}

/* Prose rhythm */
.prose { max-width: 66ch; }
.prose p {
  margin: 0 0 18px;
  font-size: 16.5px;
  line-height: 1.74;
  color: var(--ink-soft);
}
.prose strong { color: var(--ink); font-weight: 600; }
.prose ul, .prose ol {
  margin: 0 0 20px;
  padding-left: 22px;
}
.prose li {
  margin-bottom: 10px;
  font-size: 16px;
  line-height: 1.68;
  color: var(--ink-soft);
}
.prose h3 {
  margin: 28px 0 10px;
  font-family: 'Newsreader', Georgia, serif;
  font-size: 22px;
  font-weight: 500;
  color: var(--ink);
}

/* Grids */
.pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: clamp(24px, 3.5vw, 44px);
  align-items: start;
}
.lead-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.12fr) minmax(0, 0.88fr);
  gap: clamp(26px, 4vw, 52px);
  align-items: start;
}
.aside-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.18fr) minmax(0, 0.82fr);
  gap: clamp(24px, 3.5vw, 48px);
  align-items: start;
}
.aside-grid-rev {
  display: grid;
  grid-template-columns: minmax(0, 0.88fr) minmax(0, 1.12fr);
  gap: clamp(24px, 3.5vw, 48px);
  align-items: start;
}
@media (max-width: 860px) {
  .pair, .lead-grid, .aside-grid, .aside-grid-rev {
    grid-template-columns: 1fr;
  }
}

/* Editorial front-page structures */
.pub-lede {
  padding: clamp(32px, 5vw, 56px) 0 clamp(28px, 4vw, 44px);
}
.pub-issue-bar {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
  padding-bottom: 14px;
  border-bottom: 2px solid var(--rule);
  margin-bottom: 24px;
  font-size: 12px;
  color: var(--mut);
}

.cta-row {
  display: flex;
  align-items: center;
  gap: 18px;
  flex-wrap: wrap;
  margin-top: 22px;
}
.btn-story {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 15px;
  font-weight: 600;
  color: var(--ink);
  text-decoration: none;
  border-bottom: 2px solid var(--accent);
  padding-bottom: 3px;
}
.btn-story:hover { color: var(--accent); }
.btn-tech-inline {
  font-size: 13px;
  color: var(--mut);
  text-decoration: none;
  font-family: 'IBM Plex Mono', monospace;
}
.btn-tech-inline:hover { color: var(--b); text-decoration: underline; }

/* Typographic pull-stat strip (replaces boxed KPI grids) */
.stat-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 20px 36px;
  margin: 26px 0 8px;
  padding: 18px 0;
  border-top: 1px solid var(--hair);
  border-bottom: 1px solid var(--hair);
}
.stat-item {
  min-width: 150px;
  flex: 1 1 160px;
}
.stat-num {
  font-family: 'Newsreader', Georgia, serif;
  font-size: clamp(28px, 3vw, 38px);
  font-weight: 500;
  line-height: 1.08;
  color: var(--ink);
  letter-spacing: -0.01em;
}
.stat-num-accent { color: var(--accent); }
.stat-num-green { color: var(--g); }
.stat-num-blue { color: var(--b); }
.stat-cap {
  margin-top: 5px;
  font-size: 13.5px;
  line-height: 1.45;
  color: var(--mut);
}

/* Print-style conversation transcripts */
.transcript {
  background: var(--surface);
  border: 1px solid var(--hair);
  border-top: 2.5px solid var(--rule);
  padding: 20px 22px;
}
.transcript-head {
  font-size: 11px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  font-weight: 600;
  color: var(--mut);
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--hair);
}
.msg {
  padding: 9px 0 9px 14px;
  margin-bottom: 10px;
  border-left: 2.5px solid var(--hair);
  font-size: 14.5px;
  line-height: 1.56;
  color: var(--ink-soft);
}
.msg:last-child { margin-bottom: 0; }
.msg-user { border-left-color: var(--mut); }
.msg-ok { border-left-color: var(--g); background: color-mix(in srgb, var(--g) 5%, var(--surface)); padding: 10px 14px; }
.msg-cave { border-left-color: var(--accent); background: color-mix(in srgb, var(--accent) 6%, var(--surface)); padding: 10px 14px; }
.msg-note { border-left-color: var(--b); background: color-mix(in srgb, var(--b) 5%, var(--surface)); padding: 10px 14px; }
.msg-who {
  font-size: 10.5px;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  font-weight: 600;
  color: var(--mut);
  margin-bottom: 3px;
}
.msg-cave .msg-who { color: var(--accent); }
.msg-ok .msg-who { color: var(--g); }
.msg-note .msg-who { color: var(--b); }

/* Ongoing Scaling Study Dispatch Box */
.dispatch {
  background: var(--tint-warm);
  border: 1px solid color-mix(in srgb, var(--amber) 32%, var(--hair));
  border-left: 4px solid var(--amber);
  padding: clamp(22px, 3vw, 34px);
}
.scale-ladder {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 20px 0 4px;
}
@media (max-width: 640px) {
  .scale-ladder { grid-template-columns: 1fr; }
}
.scale-step {
  background: var(--surface);
  border: 1px solid var(--hair);
  padding: 12px 14px;
  font-size: 13px;
  line-height: 1.45;
}
.scale-step-done {
  border-top: 3px solid var(--g);
}
.scale-step-now {
  border-top: 3px solid var(--amber);
}
.scale-step-next {
  border-top: 3px solid var(--hair);
  opacity: 0.82;
}
.scale-tag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-weight: 600;
  margin-bottom: 4px;
}

/* Deep-Cut Bridge Bar (Layer 1 <-> Layer 2) */
.deepcut-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  margin-top: 24px;
  padding: 14px 18px;
  background: var(--tint);
  border-left: 3px solid var(--b);
  font-size: 14px;
  color: var(--ink-soft);
}
.deepcut-bar a {
  font-weight: 600;
  color: var(--b);
  text-decoration: none;
  white-space: nowrap;
}
.deepcut-bar a:hover { color: var(--accent); text-decoration: underline; }

.deepcut-footer {
  background: var(--surface);
  border: 1px solid var(--hair);
  border-top: 3px solid var(--b);
  padding: clamp(22px, 3vw, 32px);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  flex-wrap: wrap;
}
.deepcut-btn {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 10px 18px;
  background: var(--ink);
  color: var(--paper);
  text-decoration: none;
  font-size: 14px;
  font-weight: 600;
  border-radius: 3px;
  white-space: nowrap;
}
.deepcut-btn:hover {
  background: var(--b);
  color: #ffffff;
}

/* Editorial figures (Layer 1 clean visuals) */
.editorial-fig {
  margin: 0;
  padding: 22px 24px;
  background: var(--surface);
  border: 1px solid var(--hair);
}
.editorial-fig-title {
  margin: 0 0 4px;
  font-family: 'Newsreader', Georgia, serif;
  font-size: 20px;
  font-weight: 500;
  color: var(--ink);
}
.editorial-fig-sub {
  margin: 0 0 16px;
  font-size: 14px;
  line-height: 1.5;
  color: var(--mut);
}
.editorial-fig figcaption {
  margin-top: 12px;
  font-size: 13px;
  line-height: 1.5;
  color: var(--mut);
}

/* Responsive editorial dot-ratio & simple-bar charts (text never collides or clips) */
.dot-chart {
  display: flex;
  flex-direction: column;
}
.dot-row {
  padding: 12px 0;
  border-bottom: 1px solid color-mix(in srgb, var(--hair) 75%, transparent);
}
.dot-row:first-child { padding-top: 4px; }
.dot-row:last-child { padding-bottom: 4px; border-bottom: none; }
.dot-row-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 2px 16px;
}
.dot-row-label {
  font-size: 14.5px;
  font-weight: 600;
  line-height: 1.38;
  color: var(--ink);
  flex: 1 1 220px;
}
.dot-row-val {
  font-size: 14px;
  font-weight: 600;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
  line-height: 1.38;
  white-space: nowrap;
}
.dot-row-sub {
  margin-top: 2px;
  font-size: 12.5px;
  line-height: 1.45;
  color: var(--mut);
}
.dot-strip-svg {
  margin-top: 8px;
  width: 100%;
  max-width: 560px;
  height: auto;
  display: block;
}

.bar-comp {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.bar-comp-row {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.bar-comp-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 2px 16px;
}
.bar-comp-label {
  font-size: 14px;
  font-weight: 600;
  line-height: 1.36;
  color: var(--ink);
  flex: 1 1 200px;
}
.bar-comp-val {
  font-size: 13px;
  font-weight: 600;
  font-family: 'IBM Plex Mono', ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
  line-height: 1.36;
  white-space: nowrap;
}
.bar-comp-track {
  width: 100%;
  height: 11px;
  border-radius: 3px;
  background: var(--tint);
  overflow: hidden;
}
.bar-comp-fill {
  height: 100%;
  border-radius: 3px;
}
.bar-comp-note {
  font-size: 12.5px;
  line-height: 1.45;
  color: var(--mut);
}
@media (max-width: 520px) {
  .editorial-fig { padding: 16px 16px; }
  .dot-row-val, .bar-comp-val { white-space: normal; }
}

/* Honest caveats / uncertainty callout */
.caveat-box {
  background: var(--tint);
  border-left: 3px solid var(--accent);
  padding: 18px 22px;
  font-size: 15px;
  line-height: 1.66;
  color: var(--ink-soft);
}
.caveat-box strong { color: var(--ink); }

/* Layer 2: Technical Deep-Cut & Monograph styling */
.tech-banner {
  background: var(--tint);
  border-bottom: 1px solid var(--hair);
  padding: 12px 0;
  font-size: 13.5px;
}
.tech-banner-inner {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.back-story-link {
  font-weight: 600;
  color: var(--ink);
  text-decoration: none;
}
.back-story-link:hover { color: var(--accent); }

.toc {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 20px;
  padding: 12px 0;
  border-top: 1px solid var(--hair);
  border-bottom: 1px solid var(--hair);
  margin-top: 22px;
  font-size: 13px;
}
.toc a {
  text-decoration: none;
  color: var(--mut);
  font-weight: 500;
}
.toc a:hover { color: var(--ink); }

.fig-frame {
  background: var(--surface);
  border: 1px solid var(--hair);
  padding: 18px 20px;
}
.fig-frame h3 {
  margin: 0 0 4px;
  font-size: 14.5px;
  font-weight: 600;
  color: var(--ink);
}
.fig-sub {
  margin: 0 0 14px;
  font-size: 12.5px;
  color: var(--mut);
  line-height: 1.5;
}
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 18px;
  font-size: 12px;
  color: var(--mut);
  margin-top: 12px;
}
.legend span {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.sw {
  width: 10px;
  height: 10px;
  border-radius: 2px;
  display: inline-block;
}

.artifact-row {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 14px;
  margin-top: 18px;
}
.artifact-link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 12px;
  background: var(--surface);
  border: 1px solid var(--hair);
  font-family: 'IBM Plex Mono', monospace;
  font-size: 12px;
  color: var(--ink);
  text-decoration: none;
}
.artifact-link:hover {
  border-color: var(--b);
  color: var(--b);
}

/* Tables (responsive scroll wrapper) */
.table-wrap {
  width: 100%;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
  margin: 12px 0;
}
.table-wrap:first-child { margin-top: 0; }
.table-wrap:last-child { margin-bottom: 0; }
.table-wrap table {
  border-collapse: collapse;
  width: 100%;
  font-size: 13.5px;
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 13.5px;
}
th, td {
  text-align: left;
  padding: 9px 10px;
  border-bottom: 1px solid var(--hair);
  vertical-align: top;
}
th {
  font-size: 10.5px;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--mut);
  font-weight: 600;
  border-bottom: 1.5px solid var(--rule);
}
td.n, th.n {
  text-align: right;
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

/* Archival Data & Ledgers rows (index + ledger pages) */
.ledger-row {
  display: grid;
  grid-template-columns: minmax(210px, 250px) 1fr 210px;
  gap: 14px 24px;
  align-items: start;
  padding: 18px 0;
  border-bottom: 1px solid var(--hair);
  text-decoration: none;
  color: inherit;
}
.ledger-row:first-child { border-top: 1px solid var(--hair); }
.ledger-row:hover .ledger-name { color: var(--b); }
.ledger-name {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 14px;
  font-weight: 500;
  color: var(--ink);
}
.ledger-meter {
  text-align: right;
}
@media (max-width: 820px) {
  .ledger-row { grid-template-columns: 1fr; gap: 8px; }
  .ledger-meter { text-align: left; }
}

/* Claims ledger list */
.claims {
  list-style: none;
  margin: 22px 0 0;
  padding: 0;
}
.claims li {
  display: grid;
  grid-template-columns: 22px 1fr 210px 88px;
  gap: 16px;
  align-items: start;
  padding: 13px 0;
  border-bottom: 1px solid var(--hair);
}
@media (max-width: 820px) {
  .claims li { grid-template-columns: 20px 1fr; gap: 10px; }
  .claims li .ev, .claims li .st { grid-column: 2; }
}
.claims a {
  color: var(--ink);
  text-decoration: none;
  font-size: 15px;
  line-height: 1.55;
}
.claims a:hover { color: var(--b); text-decoration: underline; }
.pre {
  display: inline-block;
  white-space: nowrap;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 9.5px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--mut);
  border: 1px solid var(--hair);
  padding: 1px 5px;
  vertical-align: 1px;
  margin-left: 6px;
}
.ev {
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--mut);
}
.st {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 2px;
}
@media (max-width: 820px) {
  .st { align-items: flex-start; flex-direction: row; gap: 8px; }
}
.wd a {
  color: var(--mut);
  text-decoration: line-through;
}

/* Archive / Stories index entries */
.index-entry {
  display: grid;
  grid-template-columns: 190px 1fr;
  gap: 16px 32px;
  padding: 26px 0;
  border-bottom: 1px solid var(--hair);
  align-items: start;
}
.index-entry:first-child { border-top: 1px solid var(--hair); }
@media (max-width: 720px) {
  .index-entry { grid-template-columns: 1fr; gap: 8px; }
}

/* Epistemic grounding note ("What this is") */
.grounding-note {
  margin-top: 24px;
  padding: 18px 22px;
  background: var(--surface);
  border: 1px solid var(--hair);
  border-left: 3px solid var(--b);
  max-width: 76ch;
  font-size: 14.5px;
  line-height: 1.64;
  color: var(--ink-soft);
}
.grounding-note p { margin: 0 0 10px; }
.grounding-note p:last-child { margin-bottom: 0; }
.grounding-note strong { color: var(--ink); }
.grounding-refs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 14px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--hair);
  font-size: 13px;
}
.grounding-refs .ref-label {
  font-size: 10.5px;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  font-weight: 600;
  color: var(--mut);
}
.grounding-refs a {
  color: var(--b);
  font-weight: 500;
  text-decoration: none;
  border-bottom: 1px solid color-mix(in srgb, var(--b) 40%, transparent);
}
.grounding-refs a:hover {
  color: var(--accent);
  border-bottom-color: var(--accent);
}

/* Living Circuit & Feature Catalog (/catalog/) */
.catalog-filters {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 22px 0 8px;
}
.filter-btn {
  appearance: none;
  background: var(--surface);
  border: 1px solid var(--hair);
  color: var(--ink-soft);
  padding: 6px 12px;
  border-radius: 3px;
  font-family: inherit;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: border-color 0.15s, background 0.15s, color 0.15s;
}
.filter-btn:hover {
  border-color: var(--ink);
  color: var(--ink);
}
.filter-btn[aria-pressed="true"] {
  background: var(--ink);
  border-color: var(--ink);
  color: var(--paper);
}
.filter-btn .f-count {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 11px;
  opacity: 0.78;
  margin-left: 4px;
}
.model-group {
  border-top: 2px solid var(--rule);
  padding: clamp(26px, 4vw, 42px) 0;
}
.model-group[hidden] { display: none; }
.model-header {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px 24px;
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.model-title {
  margin: 0;
  font-size: clamp(24px, 2.8vw, 32px);
  line-height: 1.14;
  color: var(--ink);
}
.model-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 12px;
  color: var(--mut);
  margin-bottom: 18px;
}
.model-meta code { word-break: break-all; }
.entry-list {
  display: grid;
  grid-template-columns: 1fr;
  gap: 16px;
}
.entry-card {
  background: var(--surface);
  border: 1px solid var(--hair);
  border-left: 3px solid var(--hair);
  padding: 18px 20px;
}
.entry-card[data-status="causal"] { border-left-color: var(--g); }
.entry-card[data-status="correlational"] { border-left-color: var(--b); }
.entry-card[data-status="negative_contrast"] { border-left-color: var(--accent); }
.entry-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px 16px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.entry-name {
  margin: 0;
  font-family: 'Newsreader', Georgia, serif;
  font-size: 21px;
  font-weight: 500;
  line-height: 1.2;
  color: var(--ink);
}
.entry-badges {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 3px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  white-space: nowrap;
}
.badge-causal {
  background: color-mix(in srgb, var(--g) 13%, var(--surface));
  color: var(--g);
  border: 1px solid color-mix(in srgb, var(--g) 35%, transparent);
}
.badge-correlational {
  background: color-mix(in srgb, var(--b) 12%, var(--surface));
  color: var(--b);
  border: 1px solid color-mix(in srgb, var(--b) 35%, transparent);
}
.badge-negative {
  background: color-mix(in srgb, var(--accent) 12%, var(--surface));
  color: var(--accent);
  border: 1px solid color-mix(in srgb, var(--accent) 35%, transparent);
}
.kind-pill {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 3px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 10.5px;
  color: var(--mut);
  background: var(--tint);
  border: 1px solid var(--hair);
  white-space: nowrap;
}
.entry-location {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 12px;
  color: var(--mut);
  margin: 4px 0 10px;
  word-break: break-word;
}
.entry-summary {
  margin: 0 0 12px;
  font-size: 15.5px;
  line-height: 1.62;
  color: var(--ink-soft);
  max-width: 74ch;
}
.entry-details {
  border-top: 1px solid var(--hair);
  padding-top: 10px;
}
.entry-details summary {
  cursor: pointer;
  font-size: 13px;
  font-weight: 600;
  color: var(--b);
  list-style: none;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.entry-details summary::-webkit-details-marker { display: none; }
.entry-details summary::before {
  content: "+";
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 16px;
  height: 16px;
  border: 1px solid var(--hair);
  border-radius: 2px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 12px;
  line-height: 1;
  color: var(--mut);
}
.entry-details[open] summary::before { content: "−"; }
.entry-details summary:hover { color: var(--accent); }
.entry-tech-body {
  margin-top: 12px;
  padding: 14px 16px;
  background: var(--tint);
  font-size: 13.5px;
  line-height: 1.6;
  color: var(--ink-soft);
}
.entry-tech-body p { margin: 0 0 10px; }
.entry-tech-body p:last-child { margin-bottom: 0; }
.entry-tech-body strong { color: var(--ink); }
.entry-links {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--hair);
  font-size: 12.5px;
}
.entry-links a {
  text-decoration: none;
  font-weight: 500;
}
.entry-links a:hover { text-decoration: underline; }
@media (max-width: 640px) {
  .entry-card { padding: 15px 15px; }
  .entry-name { font-size: 19px; }
  .catalog-filters { gap: 6px; }
  .filter-btn { padding: 6px 10px; font-size: 12.5px; }
}

/* Lab Feed & Run Timeline (/feed/ + homepage latest-5 strip) */
.feed-stream {
  position: relative;
  padding-left: 26px;
  border-left: 2px solid var(--hair);
  max-width: 78ch;
}
.feed-item {
  position: relative;
  padding: 0 0 26px;
  margin-bottom: 26px;
  border-bottom: 1px solid var(--hair);
}
.feed-item:last-child {
  padding-bottom: 0;
  margin-bottom: 0;
  border-bottom: none;
}
.feed-item[hidden] { display: none; }
.feed-item-compact {
  padding-bottom: 20px;
  margin-bottom: 20px;
}
.feed-node {
  position: absolute;
  left: -33px;
  top: 5px;
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: var(--paper);
  border: 2.5px solid var(--mut);
}
.feed-node-finding { border-color: var(--b); background: var(--b); }
.feed-node-scale-up { border-color: var(--amber); background: var(--amber); }
.feed-node-surgery { border-color: var(--g); background: var(--g); }
.feed-node-replication { border-color: var(--v); background: var(--v); }
.feed-node-null { border-color: var(--accent); background: var(--paper); }
.feed-node-site { border-color: var(--mut); background: var(--tint); }

.feed-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
}
.feed-date {
  font-size: 12px;
  font-weight: 500;
  color: var(--mut);
  white-space: nowrap;
}
.feed-time {
  opacity: 0.72;
  font-weight: 400;
}
.feed-kind {
  display: inline-flex;
  align-items: center;
  padding: 1px 7px;
  border-radius: 3px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  white-space: nowrap;
}
.feed-kind-finding {
  color: var(--b);
  background: color-mix(in srgb, var(--b) 10%, var(--surface));
  border: 1px solid color-mix(in srgb, var(--b) 30%, transparent);
}
.feed-kind-scale-up {
  color: var(--amber);
  background: color-mix(in srgb, var(--amber) 11%, var(--surface));
  border: 1px solid color-mix(in srgb, var(--amber) 32%, transparent);
}
.feed-kind-surgery {
  color: var(--g);
  background: color-mix(in srgb, var(--g) 10%, var(--surface));
  border: 1px solid color-mix(in srgb, var(--g) 30%, transparent);
}
.feed-kind-replication {
  color: var(--v);
  background: color-mix(in srgb, var(--v) 10%, var(--surface));
  border: 1px solid color-mix(in srgb, var(--v) 30%, transparent);
}
.feed-kind-null {
  color: var(--accent);
  background: color-mix(in srgb, var(--accent) 9%, var(--surface));
  border: 1px solid color-mix(in srgb, var(--accent) 28%, transparent);
}
.feed-kind-site {
  color: var(--mut);
  background: var(--tint);
  border: 1px solid var(--hair);
}
.feed-models {
  display: inline-flex;
  flex-wrap: wrap;
  gap: 5px;
}
.feed-model {
  display: inline-block;
  padding: 1px 6px;
  border-radius: 2px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 10.5px;
  color: var(--mut);
  background: var(--tint);
  border: 1px solid var(--hair);
  white-space: nowrap;
}
.feed-headline {
  margin: 8px 0 8px;
  font-size: clamp(19.5px, 2.2vw, 23px);
  font-weight: 500;
  line-height: 1.22;
  letter-spacing: -0.008em;
  color: var(--ink);
}
.feed-item-compact .feed-headline {
  font-size: clamp(18.5px, 2vw, 21px);
  margin: 6px 0 6px;
}
.feed-body {
  margin: 0 0 12px;
  font-size: 15px;
  line-height: 1.64;
  color: var(--ink-soft);
}
.feed-item-compact .feed-body {
  font-size: 14.5px;
  line-height: 1.6;
  margin-bottom: 10px;
}
.feed-links {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 14px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 12px;
}
.feed-link {
  color: var(--b);
  font-weight: 500;
  text-decoration: none;
  border-bottom: 1px solid color-mix(in srgb, var(--b) 32%, transparent);
  padding-bottom: 1px;
  white-space: nowrap;
}
.feed-link:hover {
  color: var(--accent);
  border-bottom-color: var(--accent);
}
.feed-link-ext {
  color: var(--mut);
  font-weight: 400;
  border-bottom-color: var(--hair);
}
.feed-home-footer {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px 24px;
  flex-wrap: wrap;
  margin-top: 22px;
  padding-top: 16px;
  border-top: 1px solid var(--hair);
  max-width: 78ch;
}
.filter-btn-quiet {
  font-size: 12px;
  padding: 4px 10px;
  background: var(--paper);
}
@media (max-width: 640px) {
  .feed-stream { padding-left: 18px; }
  .feed-node { left: -25px; width: 10px; height: 10px; }
  .feed-headline { font-size: 19px; }
  .feed-links { gap: 6px 11px; font-size: 11.5px; }
}

/* Misc */
figure { margin: 0; }
svg { max-width: 100%; height: auto; display: block; }
code {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.88em;
  background: var(--tint);
  padding: 1px 5px;
  border-radius: 3px;
  overflow-wrap: anywhere;
}
footer {
  border-top: 2px solid var(--rule);
  margin-top: clamp(36px, 5vw, 64px);
  padding: 28px 0 54px;
  font-size: 13.5px;
  color: var(--mut);
  line-height: 1.7;
}
footer a { color: var(--ink); }
"""

THEME_JS = """<script>
(function(){
  const root = document.documentElement;
  const saved = localStorage.getItem('mr-theme');
  if (saved === 'dark' || saved === 'light') root.setAttribute('data-theme', saved);
  function label() {
    const dark = root.getAttribute('data-theme') === 'dark';
    const btn = document.getElementById('theme-toggle');
    if (btn) btn.textContent = dark ? 'Light paper' : 'Dark mode';
  }
  document.addEventListener('DOMContentLoaded', function() {
    label();
    const btn = document.getElementById('theme-toggle');
    if (!btn) return;
    btn.addEventListener('click', function() {
      const dark = root.getAttribute('data-theme') === 'dark';
      const next = dark ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      localStorage.setItem('mr-theme', next);
      label();
    });
  });
})();
</script>"""

# status -> (svg glyph, colour var, label). Shape is the primary channel so the table
# survives greyscale, colour blindness and forced-colors; colour only reinforces it.
GLYPH = {
 "holds":     ('<circle cx="9" cy="9" r="6" fill="var(--ink)"/>', "var(--ink)", "holds"),
 "narrowed":  ('<circle cx="9" cy="9" r="6" fill="none" stroke="var(--ink)" stroke-width="2"/>'
               '<path d="M9 3 A6 6 0 0 1 9 15 Z" fill="var(--ink)"/>', "var(--ink)", "narrowed"),
 "falsified": ('<path d="M4.5 4.5 L13.5 13.5 M13.5 4.5 L4.5 13.5" stroke="var(--r)" '
               'stroke-width="2.4" stroke-linecap="round"/>', "var(--r)", "falsified"),
 "withdrawn": ('<circle cx="9" cy="9" r="6" fill="none" stroke="var(--mut)" stroke-width="2"/>'
               '<path d="M5 13 L13 5" stroke="var(--mut)" stroke-width="2"/>', "var(--mut)", "withdrawn"),
 "retired":   ('<path d="M3.5 9 L14.5 9" stroke="var(--mut)" stroke-width="2.4" '
               'stroke-linecap="round"/>', "var(--mut)", "retired"),
 "running":   ('<circle cx="9" cy="9" r="6" fill="none" stroke="var(--amber)" stroke-width="2"/>'
               '<circle cx="9" cy="9" r="2.2" fill="var(--amber)"/>', "var(--amber)", "running"),
 "open":      ('<circle cx="9" cy="9" r="6" fill="none" stroke="var(--b)" stroke-width="2" '
               'stroke-dasharray="2.6 2.4"/>', "var(--b)", "open"),
}
