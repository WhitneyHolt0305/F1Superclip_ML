"""Colors and the shared Plotly look for every chart.

One place for colors, so the whole dashboard stays consistent.
Dark theme: it suits a pit-wall / engineering screen and makes the
orange "risk" color stand out.
"""

import plotly.graph_objects as go
import plotly.io as pio

# --- Surfaces and text -------------------------------------------------------
SURFACE = "#191919"      # chart background
PAGE = "#0b0b0b"         # page background
TEXT = "#efefef"         # main text
TEXT_2 = "#9c9c9c"       # axis labels, captions
GRID = "#303030"         # faint gridlines
AXIS = "#474747"         # baseline
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# --- Superclipping risk: one hue, dark gray -> orange -----------------------
# Low chance fades into the background, high chance glows orange.
RISK = "#e76624"
RISK_SCALE = [
    [0.00, "#3a3a3a"],
    [0.35, "#7a4127"],
    [0.65, "#b85224"],
    [1.00, "#ff8a4c"],
]
NOT_STRAIGHT = "#4a4a4a"  # corners on the track map

# --- Two-driver comparison (validated colorblind-safe pair) -----------------
DRIVER_A = "#338ced"     # blue
DRIVER_B = "#e24d8b"     # magenta

# --- Tyre compounds: F1's own colors, which engineers already know ----------
TYRES = {
    "SOFT": "#ec4647",
    "MEDIUM": "#f2c200",
    "HARD": "#e8e8e8",
    "INTERMEDIATE": "#0aac23",
    "WET": "#338ced",
}

# --- Model check: before / after / actual -----------------------------------
BEFORE = "#7a7a7a"       # gray: the guess with no track data
AFTER = RISK             # orange: the guess after qualifying
ACTUAL = TEXT            # white: what really happened

# --- Conditions (kept away from orange, which means superclip risk) --------
TRACK_TEMP = "#d28e05"   # amber
AIR_TEMP = DRIVER_A


def register_template():
    """Make every Plotly chart use the dashboard's look by default."""
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT, size=13),
        title=dict(font=dict(size=15, color=TEXT), x=0.015, xanchor="left"),
        xaxis=dict(automargin=True, gridcolor=GRID, linecolor=AXIS, zeroline=False,
                   tickfont=dict(color=TEXT_2), title=dict(font=dict(color=TEXT_2))),
        yaxis=dict(automargin=True, gridcolor=GRID, linecolor=AXIS, zeroline=False,
                   tickfont=dict(color=TEXT_2), title=dict(font=dict(color=TEXT_2))),
        legend=dict(font=dict(color=TEXT_2), bgcolor="rgba(0,0,0,0)",
                    orientation="h", yanchor="bottom", y=1.01, x=0),
        hoverlabel=dict(bgcolor="#262626", bordercolor="#474747",
                        font=dict(family=FONT, color=TEXT)),
        margin=dict(l=20, r=20, t=80, b=20),
    )
    pio.templates["briefing"] = t
    pio.templates.default = "briefing"
