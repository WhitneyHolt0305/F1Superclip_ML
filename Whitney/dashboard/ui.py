"""Page styling and the KPI card component.

Cards are plain HTML/CSS so they can look like a real product dashboard:
a tinted icon, a small uppercase label, a big number, a colored change pill,
and a small visual at the bottom (segments or a progress bar).
"""

import streamlit as st

import theme as T

# Simple line icons (drawn as SVG, no emojis)
ICONS = {
    "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
             '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12" y2="17"/>',
    "flag": '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/>'
            '<line x1="4" y1="22" x2="4" y2="15"/>',
    "battery": '<rect x="1" y="6" width="18" height="12" rx="2"/><line x1="23" y1="11" x2="23" y2="13"/>'
               '<line x1="5" y1="10" x2="5" y2="14"/><line x1="9" y1="10" x2="9" y2="14"/>',
    "speed": '<path d="M12 14l4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
    "thermo": '<path d="M14 14.8V4a2 2 0 0 0-4 0v10.8a4 4 0 1 0 4 0z"/>',
    "drop": '<path d="M12 2.7l5.7 5.6a8 8 0 1 1-11.3 0z"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
}

ICON_TINT = {  # icon color + soft circle behind it
    "red": (T.F1_RED, "rgba(225,6,0,0.16)"),
    "blue": (T.DRIVER_A, "rgba(51,140,237,0.16)"),
    "gray": ("#c9c9d1", "rgba(201,201,209,0.12)"),
    "green": (T.GOOD, "rgba(47,191,113,0.15)"),
}


def inject_css():
    st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700&display=swap');
  html, body, [class*="css"], .stMarkdown, .stTabs, button, input {{
      font-family: 'Titillium Web', system-ui, sans-serif !important; }}
  .stMarkdown p, .stMarkdown li {{ font-size:1.08rem; }}
  .block-container {{ padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1400px; }}

  /* header */
  .eyebrow {{ display:inline-block; background:{T.F1_RED}; color:#fff; font-weight:700;
             letter-spacing:.12em; font-size:.72rem; padding:3px 10px; border-radius:3px; }}
  .page-title {{ font-size:2.4rem; font-weight:700; line-height:1.1; margin:.35rem 0 .15rem 0;
                color:{T.TEXT}; }}
  .page-sub {{ color:{T.TEXT_2}; font-size:1rem; margin-bottom:1rem; }}

  /* KPI cards */
  .kpi {{ background:linear-gradient(180deg,#1c1c22 0%,{T.SURFACE} 100%);
         border:1px solid {T.BORDER}; border-radius:14px; padding:16px 18px 14px 18px;
         height:100%; min-height:190px; display:flex; flex-direction:column; gap:6px; }}
  .kpi.lead {{ border-top:3px solid {T.F1_RED}; }}
  .kpi-top {{ display:flex; align-items:center; gap:10px; }}
  .kpi-icon {{ width:36px; height:36px; border-radius:50%; display:grid; place-items:center;
              flex-shrink:0; }}
  .kpi-label {{ color:{T.TEXT_2}; font-size:.82rem; font-weight:600; letter-spacing:.09em;
               text-transform:uppercase; }}
  .kpi-row {{ display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }}
  .kpi-value {{ color:{T.TEXT}; font-size:2.3rem; font-weight:700; line-height:1.05; }}
  .kpi-unit {{ color:{T.TEXT_2}; font-size:1rem; font-weight:600; }}
  .pill {{ font-size:.78rem; font-weight:700; padding:2px 9px; border-radius:999px; white-space:nowrap; }}
  .pill.good {{ color:{T.GOOD}; background:rgba(47,191,113,.14); }}
  .pill.bad {{ color:#ff5a4f; background:rgba(225,6,0,.16); }}
  .pill.neutral {{ color:{T.TEXT_2}; background:rgba(255,255,255,.07); }}
  .kpi-foot {{ margin-top:auto; color:{T.TEXT_2}; font-size:.9rem; }}
  .segs {{ display:flex; gap:4px; margin-bottom:5px; }}
  .seg {{ flex:1; height:8px; border-radius:2px; background:#33333b; }}
  .seg.on {{ background:{T.F1_RED}; }}
  .bar {{ height:8px; border-radius:4px; background:#33333b; overflow:hidden; margin-bottom:5px; }}
  .bar > span {{ display:block; height:100%; border-radius:4px; }}

  /* takeaway banner */
  .takeaway {{ border-left:4px solid {T.F1_RED}; background:{T.SURFACE}; padding:.85rem 1.1rem;
              border-radius:6px; margin:.4rem 0 1rem 0; }}
  .section-note {{ color:{T.TEXT_2}; margin:.2rem 0 .6rem 0; }}

  /* audience / purpose strip */
  .who {{ display:grid; grid-template-columns: 1.1fr 1.4fr 1.5fr; gap:12px; margin:.2rem 0 .9rem 0; }}
  .who > div {{ background:{T.SURFACE}; border:1px solid {T.BORDER}; border-radius:10px; padding:10px 14px; }}
  .who b {{ display:block; color:{T.TEXT_2}; font-size:.75rem; letter-spacing:.1em; text-transform:uppercase;
           margin-bottom:2px; }}
  .who span {{ color:{T.TEXT}; font-size:1rem; line-height:1.35; }}
  .key {{ display:flex; gap:18px; flex-wrap:wrap; color:{T.TEXT_2}; font-size:.9rem; margin:.1rem 0 1rem 0; }}
  .key i {{ display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:6px;
           vertical-align:-1px; }}

  /* section header: a question, then the answer in one line */
  .sec {{ margin:1.2rem 0 .5rem 0; }}
  .sec .step {{ color:{T.F1_RED}; font-weight:700; font-size:.78rem; letter-spacing:.12em; }}
  .sec h3 {{ margin:.05rem 0 .15rem 0 !important; padding:0 !important; font-size:1.45rem !important;
            font-weight:700 !important; color:{T.TEXT} !important; }}
  .sec p {{ color:{T.TEXT_2}; margin:0; font-size:1.05rem; }}

  /* energy plan (div grid, so Streamlit's table styles don't apply) */
  .plan-head, .plan-row {{ display:grid; grid-template-columns: 1fr 1.6fr 1.7fr; gap:14px;
                           align-items:center; }}
  .plan-head {{ color:{T.TEXT_2}; font-size:.76rem; letter-spacing:.09em; text-transform:uppercase;
               font-weight:600; padding:0 14px 4px 14px; }}
  .plan-row {{ background:{T.SURFACE}; border:1px solid {T.BORDER}; border-radius:10px;
              padding:11px 14px; margin-bottom:8px; }}
  .plan-row.protect {{ border-left:4px solid {T.F1_RED}; }}
  .plan-row .sid {{ font-size:1.25rem; font-weight:700; color:{T.TEXT}; line-height:1.1; }}
  .plan-row .len {{ font-size:.85rem; color:{T.TEXT_2}; }}
  .plan-row .pct {{ font-size:1.1rem; font-weight:700; color:{T.TEXT}; }}
  .plan-row .rng {{ font-size:.85rem; color:{T.TEXT_2}; margin-left:6px; }}
  .plan-row .what {{ font-size:.88rem; color:{T.TEXT_2}; margin-top:4px; line-height:1.3; }}
  .chip {{ font-weight:700; font-size:.82rem; padding:3px 10px; border-radius:999px; white-space:nowrap; }}
  .chip.protect {{ color:#fff; background:{T.F1_RED}; }}
  .chip.watch {{ color:{T.TEXT}; background:#33333b; border:1px solid {T.F1_RED}; }}
  .chip.free {{ color:{T.TEXT_2}; background:#2a2a31; }}
  .minibar {{ width:100%; height:8px; background:#33333b; border-radius:4px; overflow:hidden;
             margin-top:5px; }}
  .minibar span {{ display:block; height:100%; background:{T.F1_RED}; border-radius:4px; }}

  /* takeaway cards */
  .tk {{ background:{T.SURFACE}; border:1px solid {T.BORDER}; border-left:4px solid {T.F1_RED};
        border-radius:10px; padding:14px 16px; height:100%; }}
  .tk .n {{ color:{T.F1_RED}; font-weight:700; font-size:.8rem; letter-spacing:.12em; }}
  .tk h4 {{ margin:.15rem 0 .35rem 0 !important; padding:0 !important; font-size:1.2rem !important;
           color:{T.TEXT} !important; }}
  .tk p {{ color:{T.TEXT_2}; margin:0; font-size:1rem; line-height:1.45; }}
  .tk p b {{ color:{T.TEXT}; }}

  /* tabs: flat, red underline */
  .stTabs [data-baseweb="tab"] {{ font-weight:600; letter-spacing:.02em; }}
  .stTabs [data-baseweb="tab"] p {{ font-size:1.02rem; }}
  [data-testid="stSidebar"] {{ border-right:1px solid {T.BORDER}; }}
</style>
""", unsafe_allow_html=True)


def header(eyebrow: str, title: str, sub: str):
    st.markdown(f"<span class='eyebrow'>{eyebrow}</span>"
                f"<div class='page-title'>{title}</div>"
                f"<div class='page-sub'>{sub}</div>", unsafe_allow_html=True)


def pill(text: str, kind: str = "neutral") -> str:
    return f"<span class='pill {kind}'>{text}</span>"


def segments(flags: list[bool]) -> str:
    """One small block per item; red when 'on' (e.g. a straight at risk)."""
    return "<div class='segs'>" + "".join(
        f"<div class='seg{' on' if f else ''}'></div>" for f in flags) + "</div>"


def progress(share: float, color: str = T.F1_RED) -> str:
    share = max(0.0, min(1.0, float(share)))
    return f"<div class='bar'><span style='width:{share * 100:.0f}%;background:{color}'></span></div>"


def kpi_card(label, value, icon="flag", tint="gray", unit="", badge="", foot="",
             caption="", lead=False, help=""):
    """Render one KPI card. `badge` = a pill(), `foot` = segments()/progress()."""
    color, bg = ICON_TINT[tint]
    svg = (f"<svg width='18' height='18' viewBox='0 0 24 24' fill='none' stroke='{color}' "
           f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{ICONS[icon]}</svg>")
    unit_html = f"<span class='kpi-unit'>{unit}</span>" if unit else ""
    title_attr = f" title='{help}'" if help else ""
    st.markdown(f"""
<div class='kpi{' lead' if lead else ''}'{title_attr}>
  <div class='kpi-top'>
    <div class='kpi-icon' style='background:{bg}'>{svg}</div>
    <div class='kpi-label'>{label}</div>
  </div>
  <div class='kpi-row'><span class='kpi-value'>{value}</span>{unit_html}{badge}</div>
  <div class='kpi-foot'>{foot}{caption}</div>
</div>""", unsafe_allow_html=True)


def audience_strip(who: str, problem: str, how: str):
    """Who this is for, the problem it solves, and how to use it (always on screen)."""
    st.markdown(f"<div class='who'><div><b>Built for</b><span>{who}</span></div>"
                f"<div><b>The problem</b><span>{problem}</span></div>"
                f"<div><b>How to use it</b><span>{how}</span></div></div>",
                unsafe_allow_html=True)


def color_key():
    items = "".join(f"<span><i style='background:{c}'></i>{label}</span>" for c, label in T.COLOR_KEY)
    st.markdown(f"<div class='key'><span style='font-weight:600'>Color key:</span>{items}</div>",
                unsafe_allow_html=True)


def section(step: str, question: str, answer: str):
    """Same header on every tab: STEP label, the question, the one-line answer."""
    st.markdown(f"<div class='sec'><div class='step'>{step}</div><h3>{question}</h3>"
                f"<p>{answer}</p></div>", unsafe_allow_html=True)


ACTION_TEXT = {
    "protect": ("Protect", "Harvest energy in the corners before it"),
    "watch": ("Watch", "Keep some charge in reserve"),
    "free": ("Deploy freely", "Battery should last. Use it to attack or defend"),
}


def plan_table(rows: list[dict]):
    """rows: straight, length, chance, low, high, action ('protect'/'watch'/'free')."""
    html = ("<div class='plan-head'><div>Straight</div><div>Superclip chance</div>"
            "<div>Plan</div></div>")
    for r in rows:
        label, what = ACTION_TEXT[r["action"]]
        length = f"{r['length']:,.0f} m" if r.get("length") else ""
        html += (f"<div class='plan-row {r['action']}'>"
                 f"<div><div class='sid'>{r['straight']}</div><div class='len'>{length}</div></div>"
                 f"<div><span class='pct'>{r['chance']:.0%}</span>"
                 f"<span class='rng'>range {r['low']:.0%}–{r['high']:.0%}</span>"
                 f"<div class='minibar'><span style='width:{r['chance'] * 100:.0f}%'></span></div></div>"
                 f"<div><span class='chip {r['action']}'>{label}</span>"
                 f"<div class='what'>{what}</div></div></div>")
    st.markdown(html, unsafe_allow_html=True)


def takeaway_card(n: str, title: str, text: str):
    st.markdown(f"<div class='tk'><div class='n'>{n}</div><h4>{title}</h4><p>{text}</p></div>",
                unsafe_allow_html=True)
