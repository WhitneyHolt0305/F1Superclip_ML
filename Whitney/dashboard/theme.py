"""Colors and the shared Plotly look for every chart.

One place for colors, so the whole dashboard stays consistent.
F1-style dark theme: near-black surfaces, F1 red as the one accent.
Red always means "superclip risk", so the eye goes straight to it.
"""

import plotly.graph_objects as go
import plotly.io as pio

# --- Surfaces and text -------------------------------------------------------
PAGE = "#0f0f13"         # page background
SURFACE = "#17171c"      # chart and card background
BORDER = "#2a2a31"       # card outline
TEXT = "#f2f2f2"         # main text
TEXT_2 = "#9a9aa3"       # axis labels, captions
GRID = "#2c2c33"         # faint gridlines
AXIS = "#474750"         # baseline
FONT = '"Titillium Web", system-ui, -apple-system, "Segoe UI", sans-serif'

# --- F1 red: superclip risk (one hue, dark gray -> bright red) ---------------
F1_RED = "#e10600"
RISK = F1_RED
RISK_SCALE = [
    [0.00, "#3a3a40"],
    [0.40, "#6f2320"],
    [0.70, "#b3130b"],
    [1.00, "#ff2b1c"],
]
NOT_STRAIGHT = "#44444c"  # corners on the track map
MUTED = "#6b6b75"         # "rest of the field" dots and bars

# --- Two-driver comparison (validated colorblind-safe pair) -----------------
DRIVER_A = "#338ced"     # blue  = your driver
DRIVER_B = "#d28e05"     # amber = comparison driver

# --- Good / bad for deltas on the KPI cards ----------------------------------
GOOD = "#2fbf71"
BAD = F1_RED

# --- Tyre compounds: F1's own colors, which engineers already know ----------
TYRES = {
    "SOFT": "#ec4647",
    "MEDIUM": "#f2c200",
    "HARD": "#e8e8e8",
    "INTERMEDIATE": "#0aac23",
    "WET": "#338ced",
}

# --- Model check: before / after / actual -----------------------------------
BEFORE = "#7a7a82"       # gray: the guess with no track data
AFTER = RISK             # red: the guess after qualifying
ACTUAL = TEXT            # white: what really happened

# --- Conditions: grays only (blue = your driver, red = risk) ----------------
TRACK_TEMP = "#e6e6ea"   # near white
AIR_TEMP = "#8a8a93"     # mid gray

# --- THE COLOR RULE (shown as a key on the page) ------------------------------
COLOR_KEY = [
    (F1_RED, "Superclip risk"),
    (DRIVER_A, "Your driver"),
    (DRIVER_B, "Comparison driver"),
    (MUTED, "Rest of the field"),
]


def register_template():
    """Make every Plotly chart use the dashboard's look by default."""
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT, size=15),
        title=dict(font=dict(size=18, color=TEXT), x=0.015, xanchor="left"),
        xaxis=dict(automargin=True, gridcolor=GRID, linecolor=AXIS, zeroline=False,
                   tickfont=dict(color=TEXT_2, size=14), title=dict(font=dict(color=TEXT_2, size=15))),
        yaxis=dict(automargin=True, gridcolor=GRID, linecolor=AXIS, zeroline=False,
                   tickfont=dict(color=TEXT_2, size=14), title=dict(font=dict(color=TEXT_2, size=15))),
        legend=dict(font=dict(color=TEXT_2, size=14), bgcolor="rgba(0,0,0,0)",
                    orientation="h", yanchor="bottom", y=1.01, x=0),
        hoverlabel=dict(bgcolor="#24242a", bordercolor=AXIS,
                        font=dict(family=FONT, color=TEXT)),
        margin=dict(l=20, r=20, t=80, b=20),
    )
    pio.templates["briefing"] = t
    pio.templates.default = "briefing"
