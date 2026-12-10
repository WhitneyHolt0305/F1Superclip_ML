"""Pre-Race Energy Briefing: a Streamlit dashboard for F1 race engineers.

Run it (from this folder):   uv run streamlit run app.py
"""

import pandas as pd
import streamlit as st

import analysis
import charts
import theme
import ui
from loaders import load_all

st.set_page_config(page_title="Pre-Race Energy Briefing", layout="wide")
theme.register_template()
ui.inject_css()


def show(fig):
    """Draw a Plotly chart full width, with our own theme (not Streamlit's)."""
    st.plotly_chart(fig, width="stretch", theme=None)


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
    tracks = sorted(set(preds.track) | set(laps.track))
    track = st.selectbox("Grand Prix", tracks,
                         index=tracks.index("Yas Marina") if "Yas Marina" in tracks else 0)
    sessions = sorted(set(preds.loc[preds.track == track, "session"])
                      | set(laps.loc[laps.track == track, "session"]))
    session = st.selectbox("Session", sessions,
                           index=sessions.index("Race") if "Race" in sessions else 0)
    drv_list = sorted(set(preds.loc[(preds.track == track) & (preds.session == session), "driver"])
                      | set(laps.loc[(laps.track == track) & (laps.session == session), "driver"]))
    # put drivers with a model forecast first, so the default has one
    forecast_drivers = set(preds.loc[preds.track == track, "driver"])
    drv_list = sorted(drv_list, key=lambda d: (d not in forecast_drivers, d))
    driver = st.selectbox("Your driver", drv_list,
                          format_func=lambda d: f"{d} · {names.get(d, d)}")
    others = ["(none)"] + [d for d in drv_list if d != driver]
    compare = st.selectbox("Compare with", others,
                           format_func=lambda d: d if d == "(none)" else f"{d} · {names.get(d, d)}")
    compare = None if compare == "(none)" else compare
    threshold = st.slider("Flag a straight as 'at risk' above", 0.3, 0.8, 0.5, 0.05,
                          format="%.2f")
    st.caption("The 'at risk' line sets how cautious the energy plan is.")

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
ui.header("PRE-RACE ENERGY BRIEFING", track,
          f"{session} &nbsp;·&nbsp; {driver} ({teams.get(driver, '')}) &nbsp;·&nbsp; "
          "Where will the battery run low, and what should the energy plan protect?")

if demo_files:
    st.warning("**Demo data on screen** for: " + ", ".join(demo_files) +
               ". Add your real CSVs to the `data/` folder to replace them.")

with st.expander("What is superclipping? (30-second version)"):
    st.markdown(
        "In 2026, about half of an F1 car's power comes from the battery. "
        "On long straights the battery can run low before the braking zone. "
        "The driver is still **flat out on the throttle, but the car stops speeding up, "
        "or even slows down**. That is *superclipping*. It costs lap time and makes the "
        "car easy to overtake.\n\n"
        "**Our rule:** throttle at 99% or more, with no speed gain for 4 readings in a row "
        "(about one second).\n\n"
        "**Why it matters before the race:** engineers can plan where to save "
        "(harvest) energy so the battery lasts on the straights that matter most."
    )

# =============================================================================
# KPI CARDS
# =============================================================================
trap = L.groupby("driver")["speed_trap_kph"].max().dropna() if len(L) else pd.Series(dtype=float)
k1, k2, k3, k4 = st.columns(4)

if len(Pd):
    Pd_sorted = Pd.copy()
    Pd_sorted["n"] = Pd_sorted.straight_id.str.lstrip("S").astype(int)
    Pd_sorted = Pd_sorted.sort_values("n")
    at_risk = Pd[Pd.prob_mean >= threshold].sort_values("prob_mean", ascending=False)
    worst = Pd.loc[Pd.prob_mean.idxmax()]
    drv_avg, field_avg = Pd.prob_mean.mean(), P.prob_mean.mean()
    diff = (drv_avg - field_avg) * 100

    with k1:
        ui.kpi_card("Straights at risk", f"{len(at_risk)}", icon="alert", tint="red",
                    unit=f"of {len(Pd)}", lead=True,
                    foot=ui.segments(list(Pd_sorted.prob_mean >= threshold)),
                    caption=f"Straights above {threshold:.0%} chance, in lap order")
    with k2:
        ui.kpi_card("Highest-risk straight", worst.straight_id, icon="flag", tint="red",
                    badge=ui.pill(f"{worst.prob_mean:.0%}", "bad"),
                    foot=ui.progress(worst.prob_mean),
                    caption=(f"{worst.straight_length_m:,.0f} m long"
                             if "straight_length_m" in Pd else "Chance of superclipping"))
    with k3:
        kind = "neutral" if abs(diff) < 0.5 else ("good" if diff < 0 else "bad")
        ui.kpi_card("Avg. superclip chance", f"{drv_avg:.0%}", icon="battery", tint="gray",
                    badge=ui.pill(f"{diff:+.0f} pts vs field", kind),
                    foot=ui.progress(drv_avg, theme.DRIVER_A),
                    caption="Across all straights. Lower is better.")
else:
    with k1:
        ui.kpi_card("Straights at risk", "–", icon="alert", tint="red", lead=True,
                    caption=f"No model forecast for {session}. Switch Session to Race.")
    with k2:
        ui.kpi_card("Highest-risk straight", "–", icon="flag", tint="red",
                    caption="Forecast covers the race only.")
    with k3:
        ui.kpi_card("Avg. superclip chance", "–", icon="battery", tint="gray",
                    caption="Forecast covers the race only.")

with k4:
    if driver in trap.index:
        rank = int(trap.rank(ascending=False, method="min")[driver])
        ui.kpi_card("Best speed trap", f"{trap[driver]:.0f}", unit="km/h", icon="speed",
                    tint="blue", badge=ui.pill(f"P{rank} of {len(trap)}",
                                               "good" if rank <= 3 else "neutral"),
                    foot=ui.progress((trap[driver] - trap.min()) / max(trap.max() - trap.min(), 1),
                                     theme.DRIVER_A),
                    caption="Bar = position between slowest and fastest")
    else:
        ui.kpi_card("Best speed trap", "–", icon="speed", tint="blue",
                    caption="No speed-trap reading for this driver.")

st.write("")

# =============================================================================
# TABS
# =============================================================================
tabs = st.tabs(["Superclipping", "Drivers & teams", "Speed & throttle", "Pace & tyres",
                "Conditions", "Model check", "About the data"])

# --- 1. Superclipping (the main view) ----------------------------------------
with tabs[0]:
    if not len(Pd):
        st.info(f"The model forecast covers the race. Switch **Session** to Race to see it, "
                f"or open **Drivers & teams** to see what happened in {session}.")
    else:
        if len(at_risk):
            spots = ", ".join(f"<b>{r.straight_id}</b> ({r.prob_mean:.0%})"
                              for _, r in at_risk.iterrows())
            msg = (f"<b>Engineer takeaway:</b> {driver} is likely to superclip on {spots}. "
                   f"Save energy in the corners before "
                   f"{'these straights' if len(at_risk) > 1 else 'it'} "
                   "so the battery lasts to the braking zone.")
        else:
            msg = (f"<b>Engineer takeaway:</b> no straight is above {threshold:.0%} for {driver}. "
                   "The energy plan can focus on attack and defence instead.")
        st.markdown(f"<div class='takeaway'>{msg}</div>", unsafe_allow_html=True)

        c1, c2 = st.columns([1.25, 1])
        with c1:
            show(charts.track_map(TM, Pd[["straight_id", "prob_mean"]]))
        with c2:
            show(charts.straight_intervals(Pd))
        show(charts.field_heatmap(P, driver))

# --- 2. Drivers & teams -------------------------------------------------------
with tabs[1]:
    st.markdown("<div class='section-note'>What actually happened on each driver's "
                f"fastest {session.lower()} lap, measured with the same superclip rule as "
                "the model. Covers the whole grid.</div>", unsafe_allow_html=True)
    by_drv = analysis.clip_by_driver(TE, L, teams)
    if len(by_drv):
        c1, c2 = st.columns(2)
        with c1:
            show(charts.team_superclip(by_drv, driver, compare))
        with c2:
            show(charts.clip_vs_speed(by_drv, driver, compare))
        by_str = analysis.clip_by_straight(TE, TM)
        if len(by_str):
            show(charts.field_heatmap(
                by_str, driver, value="share",
                title="Share of each straight spent superclipping (fastest lap, most on top)",
                hover_label="Share superclipping", zmax=None))
    else:
        st.info("No lap traces for this session yet.")
    pace = analysis.team_pace(L, teams)
    if len(pace):
        show(charts.team_pace(pace, teams.get(driver)))
        st.caption("Pit laps and laps more than 7% slower than a driver's usual pace "
                   "are left out.")

# --- 3. Speed & throttle -----------------------------------------------------
with tabs[2]:
    st.markdown("<div class='section-note'>See superclipping on a real lap: "
                "<b>throttle stays at 100% while the speed line flattens or drops</b>. "
                "Shaded zones are where your driver is superclipping.</div>",
                unsafe_allow_html=True)
    a = TE[TE.driver == driver]
    b = TE[TE.driver == compare] if compare else None
    if len(a):
        show(charts.speed_trace(a, b, driver, compare))
    else:
        st.info("No lap trace for this driver yet.")
    if len(trap):
        show(charts.speed_trap(L, driver, compare))
        st.caption("Superclipping caps top speed, so drivers who run out of battery often "
                   "sit lower here.")

# --- 4. Pace & tyres ---------------------------------------------------------
with tabs[3]:
    shown = [driver] + ([compare] if compare else [])
    show(charts.lap_times(L, shown))
    show(charts.tyre_strategy(L, driver))

# --- 5. Conditions -----------------------------------------------------------
with tabs[4]:
    if len(W):
        c1, c2, c3 = st.columns(3)
        with c1:
            ui.kpi_card("Track temp", f"{W.track_temp_c.iloc[0]:.0f} → {W.track_temp_c.iloc[-1]:.0f}",
                        unit="°C", icon="thermo", tint="gray", caption="Start → end of session")
        with c2:
            ui.kpi_card("Air temp", f"{W.air_temp_c.iloc[0]:.0f} → {W.air_temp_c.iloc[-1]:.0f}",
                        unit="°C", icon="thermo", tint="blue", caption="Start → end of session")
        with c3:
            rain = W.rainfall.max() > 0
            ui.kpi_card("Rain", "Yes" if rain else "No", icon="drop",
                        tint="blue" if rain else "gray", caption="Any rain during the session")
        st.write("")
        show(charts.conditions(W))
        st.caption("Hotter tracks wear tyres faster and can change how much energy "
                   "a driver harvests under braking.")
    else:
        st.info("No weather data for this session.")

# --- 6. Model check ----------------------------------------------------------
with tabs[5]:
    C = check[check.track == track]
    if len(C):
        st.markdown("<div class='section-note'><b>Can we trust the forecast?</b> Before the "
                    "weekend the model only knew the drivers and cars. After qualifying it also "
                    "had real laps from this track. Then we compared both guesses to the race."
                    "</div>", unsafe_allow_html=True)
        options = ["All drivers (average)"] + ([f"{driver} only"] if driver in set(C.driver) else [])
        who = st.radio("Show", options, horizontal=True)
        C = C if who.startswith("All") else C[C.driver == driver]
        agg = C.groupby("straight_id")[["prob_before", "prob_after", "actual_rate"]].mean().reset_index()
        miss_b = (agg.prob_before - agg.actual_rate).abs().mean() * 100
        miss_a = (agg.prob_after - agg.actual_rate).abs().mean() * 100
        better = miss_a - miss_b
        m1, m2, m3 = st.columns(3)
        with m1:
            ui.kpi_card("Avg. miss: before", f"{miss_b:.0f}", unit="pts", icon="target",
                        tint="gray", caption="No data from this track yet")
        with m2:
            ui.kpi_card("Avg. miss: after quali", f"{miss_a:.0f}", unit="pts", icon="target",
                        tint="red", lead=True,
                        badge=ui.pill(f"{better:+.0f} pts", "good" if better < 0 else "bad"),
                        caption="With practice and qualifying laps added")
        with m3:
            ui.kpi_card("Straights checked", f"{len(agg)}", icon="check", tint="green",
                        caption="Compared with the actual race")
        st.write("")
        show(charts.model_check(agg))
    else:
        st.info(f"No before/after check for {track}. The model check was run for Abu Dhabi "
                "(Yas Marina).")

# --- 7. About the data (credibility + table view) ----------------------------
with tabs[6]:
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
        "- **Sample rate:** car data arrives only about 4 times per second, so very short "
        "superclips can be missed.\n"
        "- **Our own definition:** 'superclipping' has no official F1 definition. We used "
        "99%+ throttle with no speed gain for 4 readings in a row.\n"
        "- **Top speed looks similar:** a car can also stop speeding up because of air drag "
        "at top speed, so some flagged superclips may really be the car at its limit.\n"
        "- **New rules:** 2026 is the first year of these power units, so there are few races "
        "to learn from. The ranges on the charts show this uncertainty.\n"
        "- **No team data:** teams see battery charge directly. We infer it from speed and "
        "throttle only."
    )
    st.subheader("Data tables")
    st.caption("Every chart's numbers, for anyone who prefers a table.")
    show_tbl = st.selectbox("Table", ["Predictions", "Laps", "Weather", "Model check"])
    df = {"Predictions": P, "Laps": L, "Weather": W,
          "Model check": check[check.track == track]}[show_tbl]
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download as CSV", df.to_csv(index=False),
                       f"{show_tbl.lower().replace(' ', '_')}_{track}.csv")
