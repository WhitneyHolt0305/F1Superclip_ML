"""Pre-Race Energy Briefing — a Streamlit dashboard for F1 race engineers.

Run it:   uv run streamlit run dashboard/app.py
"""

import pandas as pd
import streamlit as st

import charts
import theme
from loaders import load_all

st.set_page_config(page_title="Pre-Race Energy Briefing", page_icon="⚡", layout="wide")
theme.register_template()

# small style touches: tighter top, calmer metric labels
st.markdown("""
<style>
  .block-container {padding-top: 2rem; padding-bottom: 2rem;}
  [data-testid="stMetricLabel"] p {color: #9c9c9c; font-size: 0.85rem;}
  [data-testid="stMetricValue"] {font-size: 1.9rem;}
  .takeaway {border-left: 4px solid #e76624; background: #1f1f1f;
             padding: 0.8rem 1rem; border-radius: 4px; margin: 0.5rem 0 1rem 0;}
  .subtle {color: #9c9c9c;}
</style>
""", unsafe_allow_html=True)

tables, demo_files = load_all()
preds, tmap, tele = tables["predictions"], tables["track_map"], tables["telemetry"]
laps, weather, check = tables["laps"], tables["weather"], tables["model_check"]
drivers = tables["drivers"]
names = dict(zip(drivers.driver, drivers.full_name))
teams = dict(zip(drivers.driver, drivers.team))

# =============================================================================
# FILTERS (sidebar)
# =============================================================================
with st.sidebar:
    st.header("Briefing setup")
    tracks = sorted(preds.track.unique())
    track = st.selectbox("Grand Prix", tracks,
                         index=tracks.index("Yas Marina") if "Yas Marina" in tracks else 0)
    sessions = sorted(preds.loc[preds.track == track, "session"].unique())
    session = st.selectbox("Session", sessions, index=len(sessions) - 1)
    drv_list = sorted(preds.loc[(preds.track == track) & (preds.session == session), "driver"].unique())
    driver = st.selectbox("Your driver", drv_list,
                          format_func=lambda d: f"{d} · {names.get(d, d)}")
    others = ["(none)"] + [d for d in drv_list if d != driver]
    compare = st.selectbox("Compare with", others,
                           format_func=lambda d: d if d == "(none)" else f"{d} · {names.get(d, d)}")
    compare = None if compare == "(none)" else compare
    threshold = st.slider("Flag a straight as 'at risk' above", 0.3, 0.8, 0.5, 0.05,
                          format="%.2f")
    st.caption("Tip: the 'at risk' line sets how cautious the energy plan is.")

# slices used across the page
P = preds[(preds.track == track) & (preds.session == session)]
Pd = P[P.driver == driver]
TM = tmap[tmap.track == track]
L = laps[(laps.track == track) & (laps.session == session)]
W = weather[(weather.track == track) & (weather.session == session)]
TE = tele[(tele.track == track) & (tele.session == session)]

# =============================================================================
# HEADER
# =============================================================================
st.title(f"⚡ Pre-Race Energy Briefing — {track}")
st.markdown(f"<span class='subtle'>{session} · {driver} ({teams.get(driver, '')}) · "
            "Where will the battery run low, and what should the energy plan protect?</span>",
            unsafe_allow_html=True)

if demo_files:
    st.warning("**Demo data on screen** for: " + ", ".join(demo_files) +
               ". Add your real CSVs to the `data/` folder to replace them.", icon="⚠️")

with st.expander("What is superclipping? (30-second version)"):
    st.markdown(
        "In 2026, about half of an F1 car's power comes from the battery. "
        "On long straights the battery can run low before the braking zone. "
        "The driver is still **flat out on the throttle, but the car stops speeding up — "
        "or even slows down**. That is *superclipping*. It costs lap time and makes the "
        "car easy to overtake.\n\n"
        "**Our rule:** throttle at 99% or more while speed is falling or no longer rising.\n\n"
        "**Why it matters before the race:** engineers can plan where to save "
        "(harvest) energy so the battery lasts on the straights that matter most."
    )

# =============================================================================
# KPI ROW
# =============================================================================
at_risk = Pd[Pd.prob_mean >= threshold].sort_values("prob_mean", ascending=False)
worst = Pd.loc[Pd.prob_mean.idxmax()] if len(Pd) else None
drv_avg, field_avg = Pd.prob_mean.mean(), P.prob_mean.mean()
trap = L.groupby("driver")["speed_trap_kph"].max() if "speed_trap_kph" in L else pd.Series(dtype=float)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Straights at risk", f"{len(at_risk)} of {Pd.straight_id.nunique()}",
          help=f"Straights with a superclip chance of {threshold:.0%} or more")
if worst is not None:
    k2.metric("Highest-risk straight", f"{worst.straight_id} · {worst.prob_mean:.0%}")
k3.metric("Avg. superclip chance", f"{drv_avg:.0%}",
          delta=f"{(drv_avg - field_avg) * 100:+.0f} pts vs field", delta_color="inverse",
          help="Lower is better. Compared with the average of all drivers.")
if driver in trap.index:
    rank = int(trap.rank(ascending=False)[driver])
    k4.metric(f"Best speed trap (P{rank} of {len(trap)})", f"{trap[driver]:.0f} km/h",
              help="Fastest reading through the speed trap. P1 = fastest in the field.")

# =============================================================================
# TABS
# =============================================================================
t1, t2, t3, t4, t5, t6 = st.tabs(["⚡ Superclipping", "🏁 Speed & throttle", "⏱ Pace & tyres",
                                  "🌡 Conditions", "✅ Model check", "📋 About the data"])

# --- 1. Superclipping (the main view) ----------------------------------------
with t1:
    if len(at_risk):
        spots = ", ".join(f"<b>{r.straight_id}</b> ({r.prob_mean:.0%})" for _, r in at_risk.iterrows())
        msg = (f"<b>Engineer takeaway:</b> {driver} is likely to superclip on {spots}. "
               f"Save energy in the corners before {'these straights' if len(at_risk) > 1 else 'it'} "
               "so the battery lasts to the braking zone.")
    else:
        msg = (f"<b>Engineer takeaway:</b> no straight is above {threshold:.0%} for {driver}. "
               "The energy plan can focus on attack and defence instead.")
    st.markdown(f"<div class='takeaway'>{msg}</div>", unsafe_allow_html=True)

    c1, c2 = st.columns([1.25, 1])
    c1.plotly_chart(charts.track_map(TM, Pd[["straight_id", "prob_mean"]]), use_container_width=True, theme=None)
    c2.plotly_chart(charts.straight_intervals(Pd), use_container_width=True, theme=None)
    st.plotly_chart(charts.field_heatmap(P, driver), use_container_width=True, theme=None)

# --- 2. Speed & throttle -----------------------------------------------------
with t2:
    st.markdown("See superclipping on a real lap: **throttle stays at 100% while the speed line "
                "flattens or drops**. Shaded zones are where your driver is superclipping.")
    a = TE[TE.driver == driver]
    b = TE[TE.driver == compare] if compare else None
    if len(a):
        st.plotly_chart(charts.speed_trace(a, b, driver, compare), use_container_width=True, theme=None)
    else:
        st.info("No lap trace for this driver yet.")
    if len(trap):
        st.plotly_chart(charts.speed_trap(L, driver, compare), use_container_width=True, theme=None)
        st.caption("Superclipping caps top speed, so drivers who run out of battery often "
                   "sit lower here.")

# --- 3. Pace & tyres ---------------------------------------------------------
with t3:
    shown = [driver] + ([compare] if compare else [])
    st.plotly_chart(charts.lap_times(L, shown), use_container_width=True, theme=None)
    st.plotly_chart(charts.tyre_strategy(L, driver), use_container_width=True, theme=None)

# --- 4. Conditions -----------------------------------------------------------
with t4:
    if len(W):
        c1, c2, c3 = st.columns(3)
        c1.metric("Track temp (start → end)", f"{W.track_temp_c.iloc[0]:.0f} → {W.track_temp_c.iloc[-1]:.0f} °C")
        c2.metric("Air temp (start → end)", f"{W.air_temp_c.iloc[0]:.0f} → {W.air_temp_c.iloc[-1]:.0f} °C")
        c3.metric("Rain", "Yes" if W.rainfall.max() > 0 else "No")
        st.plotly_chart(charts.conditions(W), use_container_width=True, theme=None)
        st.caption("Hotter tracks wear tyres faster and can change how much energy "
                   "a driver harvests under braking.")
    else:
        st.info("No weather data for this session.")

# --- 5. Model check ----------------------------------------------------------
with t5:
    C = check[check.track == track]
    if len(C):
        st.markdown("**Can we trust the forecast?** Before the weekend the model only knew the "
                    "drivers and cars. After qualifying it also had real laps from this track. "
                    "Then we compared both guesses to the race.")
        who = st.radio("Show", ["All drivers (average)", f"{driver} only"], horizontal=True)
        C = C if who.startswith("All") else C[C.driver == driver]
        agg = C.groupby("straight_id")[["prob_before", "prob_after", "actual_rate"]].mean().reset_index()
        miss_b = (agg.prob_before - agg.actual_rate).abs().mean()
        miss_a = (agg.prob_after - agg.actual_rate).abs().mean()
        m1, m2, m3 = st.columns(3)
        m1.metric("Avg. miss — before", f"{miss_b * 100:.0f} pts")
        m2.metric("Avg. miss — after quali", f"{miss_a * 100:.0f} pts",
                  delta=f"{(miss_a - miss_b) * 100:+.0f} pts", delta_color="inverse")
        m3.metric("Straights checked", f"{len(agg)}")
        st.plotly_chart(charts.model_check(agg), use_container_width=True, theme=None)
    else:
        st.info(f"No before/after check for {track}. The model check was run for Abu Dhabi "
                "(Yas Marina).")

# --- 6. About the data (credibility + table view) ----------------------------
with t6:
    st.subheader("Where the data comes from")
    st.markdown(
        "- **Telemetry, laps, tyres, weather:** [OpenF1](https://openf1.org), a free, public "
        "F1 data API.\n"
        "- **Superclip chances:** our Bayesian hierarchical model (logistic regression with "
        "driver and track effects), built in our machine learning class.\n"
        "- **One row** = one straight, on one lap, for one driver."
    )
    st.subheader("Limits to keep in mind")
    st.markdown(
        "- **Sample rate:** car data arrives only a few times per second, so very short "
        "superclips can be missed.\n"
        "- **Our own definition:** 'superclipping' has no official F1 definition. We used "
        "99%+ throttle with speed falling or flat.\n"
        "- **New rules:** 2026 is the first year of these power units, so there are few races "
        "to learn from. The ranges on the charts show this uncertainty.\n"
        "- **No team data:** teams see battery charge directly. We infer it from speed and "
        "throttle only."
    )
    st.subheader("Data tables")
    st.caption("Every chart's numbers, for anyone who prefers a table.")
    show = st.selectbox("Table", ["Predictions", "Laps", "Weather", "Model check"])
    df = {"Predictions": P, "Laps": L, "Weather": W, "Model check": check[check.track == track]}[show]
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Download as CSV", df.to_csv(index=False), f"{show.lower()}_{track}.csv")
