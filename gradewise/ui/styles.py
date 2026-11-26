"""
╭──────────────────────────────────────────────────────────────────────╮
│  🎓 Agentic RAG with LangChain & LangGraph                           │
│  🎨 Week 6 · Day 2: The dashboard's look                             │
│                                                                      │
│  What this file does                                                 │
│    A layer of CSS on top of the theme in .streamlit/config.toml,     │
│    plus a handful of tiny "components" (plain HTML strings) every    │
│    page shares: hero(), section(), stat_cards(), flow(), pill(),     │
│    table(), bar_chart()...                                           │
│    One place for the look = every page feels like one product.       │
│                                                                      │
│  💡 Icons are Material Symbols (the icon font Streamlit already      │
│     ships), written as <span class="msr">name</span> in HTML and as  │
│     ":material/name:" in st.* calls. Browse them at                  │
│     https://fonts.google.com/icons                                   │
│  💡 Charts and tables are drawn as HTML/SVG on purpose: no pandas or │
│     pyarrow needed, so the UI runs even where Windows blocks their   │
│     DLLs, and it matches the report cards pixel for pixel.           │
│     🧪 TRY: swap bar_chart() for st.bar_chart on your machine.       │
│  ⏭ Used by: gradewise/ui/app.py and every page in pages/            │
╰──────────────────────────────────────────────────────────────────────╯
"""

from __future__ import annotations

import base64
import re
from collections.abc import Iterable, Sequence
from html import escape

import streamlit as st

# ── 🎨 The palette (same family as the slides and report cards) ─────────────────
NAVY = "#08090E"  # page background
SURFACE = "#10121A"  # cards, forms, inputs
RAISED = "#161925"  # hover, headers
BORDER = "#22253A"  # hairlines
VIOLET = "#8B7CFF"  # the brand accent
CYAN = "#22D3EE"
GREEN = "#34D399"
AMBER = "#F5B544"
RED = "#F87171"
TEXT = "#ECEEF6"
MUTED = "#8B90A8"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');

/* ⚠️ Don't restyle every element: Streamlit's icons are a font too (Material Symbols), and would turn into text. */
html, body, .stMarkdown, .stMarkdown p, h1, h2, h3, h4, h5, label, input, textarea, button {{
  font-family: 'Inter', system-ui, sans-serif; }}
code, pre, .gw-log, .gw-mono {{ font-family: 'JetBrains Mono', ui-monospace, monospace !important; }}
.stApp {{
  background: radial-gradient(1000px 480px at 78% -12%, rgba(139,124,255,.13), transparent 62%),
              radial-gradient(700px 380px at -10% 110%, rgba(34,211,238,.05), transparent 60%), {NAVY}; }}
.block-container {{ padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1180px; }}
h1, h2, h3, h4, h5 {{ letter-spacing: -0.015em; }}
.stMarkdown h4, .stMarkdown h5 {{ font-weight: 600; color: {TEXT}; }}
p, li {{ color: #C9CCDB; }}
hr {{ border-color: {BORDER} !important; }}

/* ── icons ── */
.msr {{ font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; font-size: 20px;
  line-height: 1; letter-spacing: normal; text-transform: none; display: inline-block; white-space: nowrap;
  direction: ltr; -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga';
  -webkit-font-smoothing: antialiased; vertical-align: middle; }}

/* ── sidebar ── */
[data-testid="stSidebar"] {{ background: #0B0C13; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebarHeader"] {{ padding-bottom: .4rem; }}
[data-testid="stSidebarNav"] {{ padding-top: .2rem; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 10px; padding: 2px 10px; margin: 1px 0; min-height: 2.1rem;
  transition: background .15s ease; }}
[data-testid="stSidebarNavLink"] span {{ color: {MUTED}; font-weight: 500; font-size: .92rem; }}
[data-testid="stSidebarNavLink"]:hover {{ background: rgba(255,255,255,.04); }}
[data-testid="stSidebarNavLink"]:hover span {{ color: {TEXT}; }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: rgba(139,124,255,.13);
  box-shadow: inset 2px 0 0 {VIOLET}; }}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color: {TEXT}; }}
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {{ color: {VIOLET}; }}
[data-testid="stSidebarNavSeparator"] {{ border-color: {BORDER}; }}
[data-testid="stLogo"] {{ height: 2.1rem; max-width: 100%; }}

.gw-side-label {{ color: #5E6380; font-size: .7rem; font-weight: 600; letter-spacing: .14em;
  text-transform: uppercase; margin: 4px 0 8px; }}
.gw-status {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; padding: 4px 14px;
  margin-top: 6px; }}
.gw-status .row {{ display: flex; justify-content: space-between; align-items: center; gap: 10px;
  padding: 9px 0; border-bottom: 1px solid rgba(34,37,58,.7); font-size: .84rem; }}
.gw-status .row:last-child {{ border-bottom: 0; }}
.gw-status .k {{ color: {MUTED}; }}
.gw-status .v {{ color: {TEXT}; font-weight: 500; display: inline-flex; align-items: center; gap: 7px;
  text-align: right; }}
.gw-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex: none; }}
.gw-dot.green {{ background: {GREEN}; box-shadow: 0 0 0 3px rgba(52,211,153,.16); }}
.gw-dot.amber {{ background: {AMBER}; box-shadow: 0 0 0 3px rgba(245,181,68,.16); }}
.gw-dot.red {{ background: {RED}; box-shadow: 0 0 0 3px rgba(248,113,113,.16); }}
.gw-dot.violet {{ background: {VIOLET}; box-shadow: 0 0 0 3px rgba(139,124,255,.18); }}
.gw-dot.cyan {{ background: {CYAN}; box-shadow: 0 0 0 3px rgba(34,211,238,.16); }}
.gw-dot.muted {{ background: {MUTED}; }}
.gw-side-foot {{ color: #5E6380; font-size: .76rem; line-height: 1.5; margin-top: 14px; }}

/* ── page header ── */
.gw-hero {{ padding: 4px 0 26px; margin-bottom: 26px; border-bottom: 1px solid {BORDER}; }}
.gw-eyebrow {{ display: inline-flex; align-items: center; gap: 8px; padding: 4px 11px 4px 9px; border-radius: 999px;
  background: rgba(139,124,255,.09); border: 1px solid rgba(139,124,255,.24); color: #BDB4FF;
  font-size: .72rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; }}
.gw-eyebrow::before {{ content: ""; width: 6px; height: 6px; border-radius: 50%; background: {VIOLET};
  box-shadow: 0 0 10px {VIOLET}; }}
.gw-hero h1 {{ font-family: 'Instrument Serif', Georgia, serif !important; font-weight: 400; font-size: 3.15rem;
  line-height: 1.04; letter-spacing: -0.01em; color: {TEXT}; margin: 16px 0 10px; padding: 0; }}
.gw-hero h1 em {{ font-style: italic; background: linear-gradient(100deg, #B3A8FF 10%, {CYAN} 95%);
  -webkit-background-clip: text; background-clip: text; color: transparent; padding-right: .06em; }}
.gw-hero p {{ color: {MUTED}; margin: 0; font-size: 1.04rem; line-height: 1.6; max-width: 760px; }}

.gw-section {{ display: flex; align-items: center; gap: 10px; margin: 26px 0 12px; }}
.gw-section .msr {{ font-size: 19px; color: {VIOLET}; width: 32px; height: 32px; border-radius: 9px;
  display: inline-grid; place-items: center; background: rgba(139,124,255,.10);
  border: 1px solid rgba(139,124,255,.2); }}
.gw-section h3 {{ font-size: 1.08rem; font-weight: 600; color: {TEXT}; margin: 0; padding: 0;
  letter-spacing: -0.01em; }}
.gw-section .cap {{ color: {MUTED}; font-size: .86rem; margin-left: auto; }}

/* ── KPI cards ── */
.gw-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px;
  margin: 6px 0 22px; }}
.gw-card {{ position: relative; background: linear-gradient(180deg, rgba(255,255,255,.028), rgba(255,255,255,.008)),
  {SURFACE}; border: 1px solid {BORDER}; border-radius: 16px; padding: 16px 18px 15px; }}
.gw-card .top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.gw-card .label {{ color: {MUTED}; font-size: .82rem; font-weight: 500; }}
.gw-card .ico {{ width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center;
  background: rgba(139,124,255,.10); color: #B3A8FF; border: 1px solid rgba(139,124,255,.18); }}
.gw-card .ico .msr {{ font-size: 17px; }}
.gw-card .value {{ color: {TEXT}; font-size: 1.95rem; font-weight: 600; letter-spacing: -0.025em; margin-top: 8px;
  font-variant-numeric: tabular-nums; line-height: 1.15; overflow-wrap: anywhere; }}
.gw-card .hint {{ color: {MUTED}; font-size: .8rem; margin-top: 4px; min-height: 1em; }}

/* ── pills ── */
.gw-pill {{ display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px;
  font-size: .75rem; font-weight: 500; margin: 0 4px 4px 0; white-space: nowrap; line-height: 1.5;
  border: 1px solid transparent; vertical-align: middle; }}
.gw-pill.violet {{ color: #C3BAFF; background: rgba(139,124,255,.12); border-color: rgba(139,124,255,.22); }}
.gw-pill.cyan {{ color: #7FE6F5; background: rgba(34,211,238,.09); border-color: rgba(34,211,238,.2); }}
.gw-pill.green {{ color: #6EE7B7; background: rgba(52,211,153,.09); border-color: rgba(52,211,153,.2); }}
.gw-pill.amber {{ color: #FACC75; background: rgba(245,181,68,.09); border-color: rgba(245,181,68,.22); }}
.gw-pill.red {{ color: #FCA5A5; background: rgba(248,113,113,.09); border-color: rgba(248,113,113,.22); }}
.gw-pill.muted {{ color: {MUTED}; background: rgba(139,144,168,.08); border-color: rgba(139,144,168,.16); }}
.gw-pill .gw-dot {{ width: 6px; height: 6px; box-shadow: none; }}
.gw-pill .msr {{ font-size: 14px; }}

/* ── the pipeline stepper ── */
.gw-flow {{ display: flex; align-items: stretch; margin: 4px 0 24px; }}
.gw-step {{ flex: 1 1 0; min-width: 0; background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px;
  padding: 13px 13px 12px; position: relative; }}
.gw-step .head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
.gw-step .ico {{ width: 32px; height: 32px; border-radius: 10px; display: grid; place-items: center;
  background: rgba(255,255,255,.04); color: {MUTED}; border: 1px solid {BORDER}; }}
.gw-step .ico .msr {{ font-size: 18px; }}
.gw-step .num {{ color: #4E5370; font-size: .7rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.gw-step .name {{ font-weight: 600; color: {TEXT}; font-size: .9rem; line-height: 1.3; }}
.gw-step .sub {{ color: {MUTED}; font-size: .76rem; margin-top: 2px; line-height: 1.35; }}
.gw-step.done {{ border-color: rgba(52,211,153,.32);
  background: linear-gradient(180deg, rgba(52,211,153,.06), transparent 70%), {SURFACE}; }}
.gw-step.done .ico {{ color: {GREEN}; background: rgba(52,211,153,.1); border-color: rgba(52,211,153,.25); }}
.gw-step.done .num {{ color: {GREEN}; }}
.gw-step.wait {{ border-color: rgba(245,181,68,.45);
  background: linear-gradient(180deg, rgba(245,181,68,.08), transparent 70%), {SURFACE};
  animation: gw-pulse 2.2s ease-in-out infinite; }}
.gw-step.wait .ico {{ color: {AMBER}; background: rgba(245,181,68,.1); border-color: rgba(245,181,68,.3); }}
.gw-step.wait .num {{ color: {AMBER}; }}
.gw-link {{ flex: 0 0 14px; align-self: center; height: 1px; background: {BORDER}; }}
.gw-link.lit {{ background: linear-gradient(90deg, rgba(52,211,153,.6), rgba(52,211,153,.25)); }}
@keyframes gw-pulse {{ 0%,100% {{ box-shadow: 0 0 0 0 rgba(245,181,68,.0); }}
  50% {{ box-shadow: 0 0 0 4px rgba(245,181,68,.12); }} }}
@media (max-width: 900px) {{ .gw-flow {{ flex-wrap: wrap; gap: 8px; }} .gw-link {{ display: none; }}
  .gw-step {{ flex: 1 1 130px; }} }}

/* ── numbered "how to" list ── */
.gw-steps {{ display: grid; gap: 10px; margin: 4px 0; }}
.gw-steps .it {{ display: flex; gap: 14px; align-items: flex-start; padding: 13px 15px; border-radius: 14px;
  background: {SURFACE}; border: 1px solid {BORDER}; }}
.gw-steps .n {{ flex: none; width: 26px; height: 26px; border-radius: 8px; display: grid; place-items: center;
  font-size: .78rem; font-weight: 600; color: #C3BAFF; background: rgba(139,124,255,.12);
  border: 1px solid rgba(139,124,255,.22); }}
.gw-steps b {{ color: {TEXT}; font-weight: 600; }}
.gw-steps .d {{ color: {MUTED}; font-size: .88rem; margin-top: 2px; line-height: 1.5; }}

/* ── list rows (recent batches) ── */
.gw-row {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 12px 14px;
  border-radius: 12px; background: {SURFACE}; border: 1px solid {BORDER}; margin-bottom: 8px; }}
.gw-row .t {{ color: {TEXT}; font-weight: 600; font-size: .86rem; }}
.gw-row .s {{ color: {MUTED}; font-size: .78rem; margin-top: 2px; }}
.gw-empty {{ color: {MUTED}; font-size: .88rem; padding: 18px; border: 1px dashed {BORDER}; border-radius: 14px;
  text-align: center; }}

/* ── review & grading pieces ── */
.gw-qhead {{ display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }}
.gw-qid {{ font-weight: 700; color: {TEXT}; font-size: 1.02rem; margin-right: 6px; }}
.gw-answer {{ background: #0C0E16; border: 1px solid {BORDER}; border-left: 2px solid {CYAN}; border-radius: 12px;
  padding: 14px 16px; color: {TEXT}; white-space: pre-wrap; font-size: .94rem; line-height: 1.6; }}
.gw-label {{ display: flex; align-items: center; gap: 7px; color: {MUTED}; font-size: .74rem; font-weight: 600;
  letter-spacing: .1em; text-transform: uppercase; margin: 6px 0 10px; }}
.gw-label .msr {{ font-size: 16px; color: {VIOLET}; }}
.gw-crit {{ padding: 12px 0; border-bottom: 1px solid rgba(34,37,58,.8); }}
.gw-crit:first-child {{ padding-top: 2px; }}
.gw-crit .top {{ display: flex; justify-content: space-between; gap: 8px; font-weight: 600; color: {TEXT}; }}
.gw-crit .top .m {{ font-variant-numeric: tabular-nums; color: #C3BAFF; }}
.gw-crit .why {{ color: {TEXT}; margin: 6px 0 6px; font-size: .9rem; }}
.gw-muted {{ color: {MUTED}; font-size: .86rem; line-height: 1.5; }}
.gw-log {{ background: #0A0B12; border: 1px solid {BORDER}; border-radius: 14px; padding: 12px 14px;
  font-size: .78rem; line-height: 1.75; max-height: 380px; overflow-y: auto; color: #C9CCDB; }}
.gw-log .msr {{ font-size: 14px; margin: 0 4px 2px 6px; color: {MUTED}; }}
.gw-log .stage {{ color: #B3A8FF; }} .gw-log .who {{ color: {CYAN}; }} .gw-log .t {{ color: #4E5370; }}
.gw-log .ok .msr {{ color: {GREEN}; }} .gw-log .warn .msr {{ color: {AMBER}; }} .gw-log .bad .msr {{ color: {RED}; }}

/* ── tables ── */
.gw-table-wrap {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; overflow: hidden;
  margin: 4px 0 18px; }}
table.gw-table {{ width: 100%; border-collapse: collapse; font-size: .88rem; }}
table.gw-table th {{ text-align: left; color: {MUTED}; font-weight: 500; font-size: .74rem; letter-spacing: .06em;
  text-transform: uppercase; background: rgba(255,255,255,.02); border-bottom: 1px solid {BORDER};
  padding: 11px 16px; }}
table.gw-table td {{ border-bottom: 1px solid rgba(34,37,58,.7); padding: 12px 16px; color: {TEXT};
  vertical-align: top; }}
table.gw-table tr:last-child td {{ border-bottom: 0; }}
table.gw-table tr:hover td {{ background: rgba(139,124,255,.045); }}
table.gw-table code {{ font-size: .8rem; }}

/* ── Streamlit widgets ── */
[data-testid="stForm"] {{ border-color: {BORDER} !important; border-radius: 18px !important; }}
[data-testid="stForm"] {{
  background: linear-gradient(180deg, rgba(255,255,255,.022), rgba(255,255,255,.006)), {SURFACE};
  padding: 22px 24px 20px; }}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
  background: linear-gradient(135deg, #9A8CFF 0%, #7461FF 100%) !important;
  border: 1px solid rgba(255,255,255,.12) !important;
  border-radius: 11px !important; font-weight: 600 !important; padding: .5rem 1.05rem !important;
  color: #FFFFFF !important;
  box-shadow: 0 8px 24px -8px rgba(124,97,255,.7), inset 0 1px 0 rgba(255,255,255,.18) !important;
  transition: transform .12s ease, box-shadow .2s ease !important; }}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {{
  transform: translateY(-1px);
  box-shadow: 0 12px 28px -8px rgba(124,97,255,.85), inset 0 1px 0 rgba(255,255,255,.2) !important; }}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p,
[data-testid="stBaseButton-primary"] span, [data-testid="stBaseButton-primaryFormSubmit"] span {{ color: #FFFFFF; }}
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {{
  background: rgba(255,255,255,.03) !important; border: 1px solid {BORDER} !important; border-radius: 11px !important;
  font-weight: 500 !important; }}
[data-testid="stBaseButton-secondary"]:hover {{ border-color: rgba(139,124,255,.5) !important;
  background: rgba(139,124,255,.07) !important; }}
[data-testid="stPageLink"] a {{ border-radius: 10px; padding: 6px 12px 6px 8px; border: 1px solid {BORDER};
  background: rgba(255,255,255,.02); display: inline-flex; width: auto; }}
[data-testid="stPageLink"] a:hover {{ border-color: rgba(139,124,255,.5); background: rgba(139,124,255,.07); }}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="base-input"] {{
  border-radius: 11px !important; }}
[data-testid="stFileUploaderDropzone"] {{ border: 1px dashed #33374F !important; border-radius: 12px !important;
  background: rgba(255,255,255,.015) !important; }}
[data-testid="stAlertContainer"] {{ border-radius: 14px; border: 1px solid transparent; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
  background: rgba(139,124,255,.08); border-color: rgba(139,124,255,.22); color: #D7D2FF; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
  background: rgba(52,211,153,.07); border-color: rgba(52,211,153,.22); color: #BDF3DD; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
  background: rgba(245,181,68,.07); border-color: rgba(245,181,68,.25); color: #FBE2B0; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
  background: rgba(248,113,113,.07); border-color: rgba(248,113,113,.25); color: #FCCACA; }}
[data-testid="stAlertContainer"] p {{ color: inherit; }}

[data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {BORDER}; }}
[data-testid="stTabs"] [data-baseweb="tab"] {{ padding: 8px 4px; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: {VIOLET}; height: 2px; }}
[data-testid="stExpander"] details {{ border-radius: 14px; border-color: {BORDER}; background: {SURFACE}; }}
[data-testid="stIFrame"] {{ border-radius: 18px; border: 1px solid {BORDER}; background: #EEF0F8; }}
[data-testid="stProgressBarTrack"] {{ background: rgba(255,255,255,.06) !important; border-radius: 99px; }}
[data-testid="stProgressBarTrack"] > div {{ background: linear-gradient(90deg, {VIOLET}, {CYAN}) !important;
  border-radius: 99px; }}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
[data-testid="stChatMessage"] {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 16px;
  padding: 14px 16px; }}
[data-testid="stChatInput"] > div {{ border-radius: 14px; border-color: {BORDER}; }}
[data-testid="stToast"] {{ border-radius: 12px; }}
[data-testid="stHeader"] {{ background: transparent; }}
</style>
"""


def inject() -> None:
    """Add the CSS to the page. Call once per run (app.py does it before any page draws)."""
    st.html(CSS)


def html(markup: str) -> None:
    """Draw raw HTML. ⚠️ escape() anything that came from a user or a model before putting it in here."""
    st.html(markup)


def icon(name: str) -> str:
    """A Material Symbols icon as HTML, e.g. icon("check_circle"). Names: https://fonts.google.com/icons"""
    return f'<span class="msr">{escape(name)}</span>'


def _icon_or_text(value: str) -> str:
    """'check' → the Material icon; anything else (an emoji, say) is shown as it is."""
    return icon(value) if re.fullmatch(r"[a-z0-9_]+", value or "") else escape(value or "")


def hero(title: str, subtitle: str = "", kicker: str = "GradeWise") -> None:
    """The page header. 💡 Wrap a word in *stars* to set it in the italic accent: "Grade *a batch*"."""
    safe = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escape(title))
    html(
        f'<div class="gw-hero"><div class="gw-eyebrow">{escape(kicker)}</div>'
        f"<h1>{safe}</h1><p>{escape(subtitle)}</p></div>"
    )


def section(title: str, icon_name: str = "", caption: str = "") -> None:
    """A sub-heading inside a page: an icon tile, a title and an optional caption on the right."""
    ico = icon(icon_name) if icon_name else ""
    cap = f'<span class="cap">{escape(caption)}</span>' if caption else ""
    html(f'<div class="gw-section">{ico}<h3>{escape(title)}</h3>{cap}</div>')


def pill(text: str, colour: str = "violet", *, dot: bool = False) -> str:
    lead = f'<span class="gw-dot {colour}"></span>' if dot else ""
    return f'<span class="gw-pill {colour}">{lead}{escape(text)}</span>'


def stat_cards(cards: Iterable[Sequence[object]]) -> None:
    """A responsive row of KPI cards: [(label, value), (label, value, hint) or (label, value, hint, icon), ...]."""
    parts = []
    for card in cards:
        label, value, hint, ico = (*card, "", "")[:4]
        badge = f'<div class="ico">{icon(str(ico))}</div>' if ico else ""
        parts.append(
            f'<div class="gw-card"><div class="top"><div class="label">{escape(str(label))}</div>{badge}</div>'
            f'<div class="value">{escape(str(value))}</div><div class="hint">{escape(str(hint))}</div></div>'
        )
    html(f'<div class="gw-cards">{"".join(parts)}</div>')


def flow(steps: Sequence[tuple[str, str, str, str]]) -> None:
    """The pipeline stepper: [(icon, name, subtitle, state)], state = "done" | "wait" | ""."""
    parts = []
    for i, (ico, name, sub, state) in enumerate(steps):
        if i:
            lit = "lit" if state == "done" and steps[i - 1][3] == "done" else ""
            parts.append(f'<div class="gw-link {lit}"></div>')
        parts.append(
            f'<div class="gw-step {state}"><div class="head"><div class="ico">{_icon_or_text(ico)}</div>'
            f'<div class="num">{i + 1:02d}</div></div>'
            f'<div class="name">{escape(name)}</div><div class="sub">{escape(sub)}</div></div>'
        )
    html(f'<div class="gw-flow">{"".join(parts)}</div>')


def table(headers: Sequence[str], rows: Iterable[Sequence[str]], *, raw: bool = False) -> None:
    """A themed HTML table. Cells are escaped unless raw=True (then YOU must have escaped them)."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell if raw else escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows
    )
    html(
        f'<div class="gw-table-wrap"><table class="gw-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    max_value: float | None = None,
    suffix: str = "",
    colours: Sequence[str] | None = None,
    height: int = 230,
) -> None:
    """A small vertical bar chart as inline SVG (crisp, themed, and no extra dependencies)."""
    if not values:
        return
    n = len(values)
    top = max_value or max(values) or 1
    width, pad, label_h = max(340, 70 * n), 26, 34
    bar_w = min(54.0, (width - pad * 2) / n * 0.5)
    plot_h = height - label_h - 28
    base_y = 22 + plot_h
    grid = "".join(
        f'<line x1="{pad}" y1="{base_y - plot_h * f:.1f}" x2="{width - pad}" y2="{base_y - plot_h * f:.1f}" '
        f'stroke="{BORDER}" stroke-dasharray="2 5"/>'
        for f in (0.25, 0.5, 0.75, 1.0)
    )
    bars = []
    for i, (label, value) in enumerate(zip(labels, values, strict=True)):
        slot = (width - pad * 2) / n
        x = pad + slot * i + (slot - bar_w) / 2
        h = max(3.0, plot_h * (value / top))
        y = base_y - h
        colour = colours[i % len(colours)] if colours else "url(#gw-grad)"
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="8" fill="{colour}" '
            f'fill-opacity="{0.9 if value else 0.35}"/>'
            f'<text x="{x + bar_w / 2:.1f}" y="{y - 8:.1f}" fill="{TEXT}" font-size="12.5" font-weight="600" '
            f'text-anchor="middle">{value:g}{escape(suffix)}</text>'
            f'<text x="{x + bar_w / 2:.1f}" y="{height - 10}" fill="{MUTED}" font-size="12" '
            f'text-anchor="middle">{escape(str(label))}</text>'
        )
    svg = (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" preserveAspectRatio="xMidYMid meet" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="Inter, Segoe UI, sans-serif">'
        f'<defs><linearGradient id="gw-grad" x1="0" y1="1" x2="0" y2="0">'
        f'<stop offset="0" stop-color="{VIOLET}"/><stop offset="1" stop-color="{CYAN}"/></linearGradient></defs>'
        f'{grid}<line x1="{pad}" y1="{base_y}" x2="{width - pad}" y2="{base_y}" stroke="#33374F"/>'
        f"{''.join(bars)}</svg>"
    )
    # ⚠️ st.html sanitises its input and drops inline <svg>, so the chart travels as an <img> data URL instead.
    src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    img = f'<img src="{src}" style="width:100%" alt="bar chart"/>'
    html(f'<div class="gw-card" style="padding:14px 16px 8px">{img}</div>')


def band_colour(band: str) -> str:
    return {"A": "green", "B": "cyan", "C": "violet", "D": "amber"}.get(band, "red")
