"""
AeroLab - visual theme and small reusable UI pieces.

Everything visual lives here (CSS, KPI cards, tables, Plotly styling) so the
pages in ui/views.py stay readable.
"""
import html as _html

import streamlit as st

from core.aero import isa_atmosphere

C = dict(
    bg="#070b14", panel="#0d1424", panel2="#111b30", border="#1d2a45",
    text="#e6edf7", muted="#8aa0c2", dim="#6f819f",
    cyan="#22d3ee", amber="#fbbf24", violet="#a78bfa", green="#34d399",
    red="#f87171", pink="#f472b6", blue="#60a5fa",
)
SERIES = [C["cyan"], C["amber"], C["violet"]]          # colors for compared aircraft
TONES = {"": C["cyan"], "accent": C["cyan"], "ok": C["green"],
         "warn": C["amber"], "bad": C["red"], "violet": C["violet"]}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* Font: set it on text elements only. A blanket [class*="st-"] rule would also
   replace Streamlit's icon font and print icon names as words. Icons are spans. */
html, body, .stApp, .stApp :is(h1, h2, h3, h4, h5, h6, p, li, label, input, textarea, button) {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 70% -10%, #0e1a33 0%, #070b14 60%); }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #0a1120; border-right: 1px solid #16223c; }
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
.brand { display:flex; align-items:center; gap:10px; margin: 2px 0 2px 0; }
.brand .logo { width:30px; height:30px; border-radius:9px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg,#22d3ee,#6366f1); color:#04111f; font-weight:800; font-size:16px; }
.brand .name { font-weight:700; font-size:19px; letter-spacing:.14em; }
.brand-sub { color:#6f819f; font-size:11px; letter-spacing:.08em; line-height:1.5; margin: 0 0 8px 40px; }
.side-h { font-size:10.5px; letter-spacing:.14em; color:#6f819f; font-weight:600; margin: 14px 0 2px 0; text-transform:uppercase; }
/* navigation: every entry the same width, height and alignment */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([role="radiogroup"]),
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] [data-testid="stRadio"] > div { width: 100% !important; }
[data-testid="stSidebar"] [role="radiogroup"] { flex-direction: column; gap: 2px; width: 100%; align-items: stretch; }
[data-testid="stSidebar"] [role="radiogroup"] label { box-sizing: border-box; width: 100%; max-width: 100%; min-height: 38px;
  margin: 0; padding: 7px 10px; align-items: center; border-radius: 9px; border: 1px solid transparent; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#0f1b33; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:#0c2a3a; border-color:#155e75; }
[data-testid="stSidebar"] hr { border-color:#16223c; margin: 0.8rem 0; }

/* ---------- page header ---------- */
.hero { position:relative; overflow:hidden; border:1px solid #1d2a45; border-radius:18px; padding:20px 26px; margin-bottom:16px;
  background: linear-gradient(120deg,#0d1830 0%,#0f2142 55%,#10264d 100%); }
.hero:after { content:""; position:absolute; right:-80px; top:-80px; width:260px; height:260px; border-radius:50%;
  background: radial-gradient(circle,#22d3ee33 0%,transparent 70%); }
.hero .eyebrow { color:#22d3ee; font-size:11px; letter-spacing:.2em; font-weight:600; text-transform:uppercase; }
.hero-title { color:#f1f6ff; margin:4px 0 2px 0; font-size:clamp(21px, 3vw, 28px); line-height:1.25; font-weight:700; letter-spacing:-.01em; }
.hero .hero-sub { margin:0; color:#8aa0c2; font-size:14px; }
.chips { margin-top:12px; display:flex; flex-wrap:wrap; gap:8px; }
.chip { display:inline-flex; align-items:center; gap:6px; background:#0b1730; border:1px solid #20335a; color:#bcd0f0;
  border-radius:999px; padding:3px 11px; font-size:12px; }
.chip b { color:#fff; font-weight:600; font-family:'JetBrains Mono',ui-monospace,monospace; font-size:11.5px; }

/* ---------- KPI cards ---------- */
.kpi-grid { display:grid; grid-template-columns: repeat(var(--n,3), minmax(0,1fr)); gap:12px; margin: 6px 0 12px 0; }
.kpi { position:relative; overflow:hidden; min-width:0; container-type:inline-size; background:linear-gradient(180deg,#0f1930 0%,#0b1325 100%);
  border:1px solid #1d2a45; border-radius:14px; padding:13px 16px 12px 18px; }
.kpi:before { content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:var(--tone,#22d3ee); }
.kpi-l { font-size:10.5px; letter-spacing:.1em; text-transform:uppercase; color:#8aa0c2; font-weight:600; }
.kpi-v { font-family:'JetBrains Mono',ui-monospace,monospace; font-size:25px; font-size:clamp(17px, 12cqi, 25px); font-weight:600; color:#f1f6ff; margin-top:6px; line-height:1.2; overflow-wrap:anywhere; }
.kpi-u { font-size:12.5px; color:#8aa0c2; margin-left:6px; font-weight:500; }
.kpi-s { font-size:11.5px; color:#6f819f; margin-top:5px; }

/* ---------- section headings, callouts, tables ---------- */
.sec { display:flex; flex-wrap:wrap; align-items:baseline; gap:12px; margin:24px 0 6px 0; }
.sec .sec-title { font-size:13px; letter-spacing:.12em; text-transform:uppercase; color:#cfe0ff; font-weight:600; }
.sec span { color:#6f819f; font-size:12px; }
.call { border:1px solid; border-radius:12px; padding:10px 14px; font-size:13px; margin:8px 0; line-height:1.5; }
.call b { font-weight:600; }
.call.warn { background:#2a2008; border-color:#6b5316; color:#fde68a; }
.call.bad  { background:#2b1012; border-color:#7f1d1d; color:#fecaca; }
.call.ok   { background:#07251c; border-color:#14573f; color:#a7f3d0; }
.call.info { background:#0a1d33; border-color:#1d4d7a; color:#bae6fd; }
.badge { display:inline-block; border-radius:999px; padding:3px 12px; font-size:12px; font-weight:600; letter-spacing:.04em; border:1px solid; }
.badge.ok { color:#6ee7b7; border-color:#14573f; background:#07251c; }
.badge.warn { color:#fcd34d; border-color:#6b5316; background:#2a2008; }
.badge.bad { color:#fca5a5; border-color:#7f1d1d; background:#2b1012; }
.tbl-wrap { width:100%; overflow-x:auto; }
table.tbl { width:100%; border-collapse:collapse; font-size:13px; margin: 6px 0 10px 0; }
table.tbl th { text-align:right; font-size:10.5px; letter-spacing:.1em; text-transform:uppercase; color:#8aa0c2; padding:8px 12px; border-bottom:1px solid #1d2a45; font-weight:600; }
table.tbl th:first-child, table.tbl td:first-child { text-align:left; }
table.tbl td { text-align:right; padding:8px 12px; border-bottom:1px solid #121d36; font-family:'JetBrains Mono',ui-monospace,monospace; color:#dbe6fa; }
table.tbl td:first-child { font-family:'Inter',system-ui,sans-serif; color:#aebfdc; }
table.tbl tr:hover td { background:#0e1830; }
table.tbl td.best { color:#22d3ee; font-weight:600; }
table.tbl td .u { color:#6f819f; font-size:11px; margin-left:4px; font-family:'Inter',sans-serif; }
.foot { color:#51627f; font-size:11.5px; margin-top:26px; text-align:center; }

/* ---------- misc widget polish ---------- */
button[data-baseweb="tab"] { font-weight:600; letter-spacing:.03em; }
[data-testid="stExpander"] { border:1px solid #1d2a45; border-radius:12px; background:#0b1325; }
div[data-testid="stAlert"] { border-radius:12px; }
.stButton button, .stDownloadButton button { height:auto; min-height:2.5rem; white-space:normal; }
.kpi-l, .kpi-s, .chip, .call, .badge { overflow-wrap:break-word; }
.chip { max-width:100%; }
.ruler-key { display:flex; flex-wrap:wrap; gap:6px 18px; font-size:12px; margin:2px 6px; }

/* ---------- narrower windows ---------- */
@media (max-width: 1100px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0,1fr)); } }
@media (max-width: 640px) {
  .block-container { padding-left:1rem; padding-right:1rem; }
  .kpi-grid { grid-template-columns: minmax(0,1fr); }
  .hero { padding:16px 16px; }
}
</style>
"""


def air_density(altitude_m):
    return isa_atmosphere(altitude_m).density


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return _html.escape(str(text))


def hero(eyebrow, title, subtitle="", chips=None):
    """Page header banner. chips = list of (label, value) pairs."""
    parts = [f'<div class="hero"><div class="eyebrow">{esc(eyebrow)}</div><div class="hero-title">{esc(title)}</div>']
    if subtitle:
        parts.append(f'<div class="hero-sub">{esc(subtitle)}</div>')
    if chips:
        parts.append('<div class="chips">')
        for label, value in chips:
            parts.append(f'<span class="chip">{esc(label)} <b>{esc(value)}</b></span>')
        parts.append("</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def section(title, hint=""):
    hint_html = f"<span>{esc(hint)}</span>" if hint else ""
    st.markdown(f'<div class="sec"><div class="sec-title">{esc(title)}</div>{hint_html}</div>', unsafe_allow_html=True)


def callout(kind, text):
    """kind: warn | bad | ok | info. `text` may contain <b> tags."""
    st.markdown(f'<div class="call {kind}">{text}</div>', unsafe_allow_html=True)


def badge(kind, text):
    return f'<span class="badge {kind}">{esc(text)}</span>'


def kpi(label, value, unit="", sub="", tone=""):
    color = TONES.get(tone, C["cyan"])
    unit_html = f'<span class="kpi-u">{esc(unit)}</span>' if unit else ""
    sub_html = f'<div class="kpi-s">{esc(sub)}</div>' if sub else ""
    return (f'<div class="kpi" style="--tone:{color}"><div class="kpi-l">{esc(label)}</div>'
            f'<div class="kpi-v">{esc(value)}{unit_html}</div>{sub_html}</div>')


def kpi_row(cards):
    """cards = list of kpi(...) strings."""
    st.markdown(f'<div class="kpi-grid" style="--n:{len(cards)}">{"".join(cards)}</div>',
                unsafe_allow_html=True)


def table(headers, rows):
    """rows = list of (label, [cell, ...], best_index_or_None). Cells are strings."""
    out = ['<div class="tbl-wrap"><table class="tbl"><thead><tr><th></th>']
    out += [f"<th>{esc(h)}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for label, cells, best in rows:
        out.append(f"<tr><td>{esc(label)}</td>")
        for i, cell in enumerate(cells):
            cls = ' class="best"' if best == i else ""
            out.append(f"<td{cls}>{cell}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    st.markdown("".join(out), unsafe_allow_html=True)


# ---------------------------------------------------------------- plotly
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def style_fig(fig, height=360, legend=True):
    """Apply the AeroLab chart look to a Plotly figure."""
    fig.update_layout(
        template="plotly_dark", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,20,36,0.55)",
        font=dict(family="Inter, system-ui, sans-serif", color=C["text"], size=12),
        margin=dict(l=8, r=12, t=56, b=8),
        legend=dict(orientation="h", yref="container", y=0, yanchor="bottom", x=0, xanchor="left",
                    bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        showlegend=legend, hovermode="x unified",
        hoverlabel=dict(bgcolor="#0d1424", bordercolor="#1d2a45", font=dict(family="Inter", size=12)),
        title=dict(font=dict(size=13, color="#cfe0ff"), x=0.0, xanchor="left"),
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_xaxes(gridcolor="#16223c", zeroline=False, linecolor="#1d2a45", ticks="outside", tickcolor="#1d2a45")
    fig.update_yaxes(gridcolor="#16223c", zeroline=False, linecolor="#1d2a45", ticks="outside", tickcolor="#1d2a45")
    return fig


def show_fig(fig):
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG)


def show_html(html, height):
    """Show an HTML/JavaScript page inside the app (works on old and new Streamlit)."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height)
