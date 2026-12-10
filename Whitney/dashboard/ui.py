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
         height:100%; min-height:172px; display:flex; flex-direction:column; gap:6px; }}
  .kpi.lead {{ border-top:3px solid {T.F1_RED}; }}
  .kpi-top {{ display:flex; align-items:center; gap:10px; }}
  .kpi-icon {{ width:36px; height:36px; border-radius:50%; display:grid; place-items:center;
              flex-shrink:0; }}
  .kpi-label {{ color:{T.TEXT_2}; font-size:.74rem; font-weight:600; letter-spacing:.09em;
               text-transform:uppercase; }}
  .kpi-row {{ display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }}
  .kpi-value {{ color:{T.TEXT}; font-size:2.1rem; font-weight:700; line-height:1.05; }}
  .kpi-unit {{ color:{T.TEXT_2}; font-size:1rem; font-weight:600; }}
  .pill {{ font-size:.78rem; font-weight:700; padding:2px 9px; border-radius:999px; white-space:nowrap; }}
  .pill.good {{ color:{T.GOOD}; background:rgba(47,191,113,.14); }}
  .pill.bad {{ color:#ff5a4f; background:rgba(225,6,0,.16); }}
  .pill.neutral {{ color:{T.TEXT_2}; background:rgba(255,255,255,.07); }}
  .kpi-foot {{ margin-top:auto; color:{T.TEXT_2}; font-size:.8rem; }}
  .segs {{ display:flex; gap:4px; margin-bottom:5px; }}
  .seg {{ flex:1; height:8px; border-radius:2px; background:#33333b; }}
  .seg.on {{ background:{T.F1_RED}; }}
  .bar {{ height:8px; border-radius:4px; background:#33333b; overflow:hidden; margin-bottom:5px; }}
  .bar > span {{ display:block; height:100%; border-radius:4px; }}

  /* takeaway banner */
  .takeaway {{ border-left:4px solid {T.F1_RED}; background:{T.SURFACE}; padding:.85rem 1.1rem;
              border-radius:6px; margin:.4rem 0 1rem 0; }}
  .section-note {{ color:{T.TEXT_2}; margin:.2rem 0 .6rem 0; }}

  /* tabs: flat, red underline */
  .stTabs [data-baseweb="tab"] {{ font-weight:600; letter-spacing:.02em; }}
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
