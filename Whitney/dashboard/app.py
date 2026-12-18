"""Pre-Race Energy Briefing: a Streamlit dashboard for F1 race engineers.

Run it (from this folder):   uv run streamlit run app.py

The page reads as a story, one tab per step:
  1 Energy plan -> 2 Drivers & teams -> 3 On the lap -> 4 Can we trust it?
  -> 5 Race context -> 6 Takeaways   (+ About the data)
"""

from pathlib import Path

import pandas as pd
import streamlit as st

import analysis
import forecast
import charts
import theme
import ui
from loaders import load_all

st.set_page_config(page_title="Pre-Race Energy Briefing", layout="wide")
theme.register_template()
ui.inject_css()

# Facts from the group's model notebooks (PredictSuperclipping.qmd / BayesianModelFit.qmd).
# Edit here if the model is re-run.
MODEL_FACTS = {
    "races": 20,
    "models_tested": 6,
    "accuracy_low": 81.1,
    "accuracy_high": 81.5,
    "odds_per_100m": 2.1,
}


def show(fig):
    """Draw a Plotly chart full width, with our own theme (not Streamlit's)."""
    st.plotly_chart(fig, width="stretch", theme=None)


def join_names(items: list[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


@st.cache_resource(show_spinner="Loading the model...")
def get_fit(path: str, changed: float):
    return forecast.load_fit(Path(path))


@st.cache_data(show_spinner=False)
def get_layouts(folder: str, changed: float):
    return forecast.track_straights(Path(folder))


FIT_LABELS = {
    "after_yas": "2026 + Abu Dhabi quali",
    "development": "Before Abu Dhabi",
    "latest": "Latest update",
}


def fit_label(p: Path) -> str:
    if "latest" in p.name:                               # bayes_fit_latest_20261218-0930.nc
        stamp = p.stem.split("_")[-1]
        try:
            from datetime import datetime
            return "Latest update · " + datetime.strptime(stamp, "%Y%m%d-%H%M").strftime("%b %d, %H:%M")
        except ValueError:
            return "Latest update"
    for key, label in FIT_LABELS.items():
        if key in p.name:
            return label
    return p.stem


def show_name(event: str) -> str:
    """Model event name -> the name used on the dashboard."""
    back = {v: k for k, v in forecast.EVENT_ALIASES.items()}
    return back.get(event, event)


MODEL_DIR = forecast.model_dir()
FITS = forecast.available_fits(MODEL_DIR) if MODEL_DIR else []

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

    fit, layouts = None, None
    if FITS:
        fit_path = st.selectbox("Model version", FITS, format_func=fit_label,
                                help="Which saved fit to forecast with. Run update_model.py "
                                     "to add a newer one.")
        fit = get_fit(str(fit_path), fit_path.stat().st_mtime)
        layouts = get_layouts(str(MODEL_DIR), fit_path.stat().st_mtime)
        demo_files = [f for f in demo_files if f != "predictions.csv"]   # live model replaces it

    model_tracks = sorted(show_name(e) for e in layouts.event.unique()) if fit else []
    tracks = sorted(set(model_tracks) | set(preds.track) | set(laps.track))
    track = st.selectbox("Grand Prix", tracks,
                         index=tracks.index("Yas Marina") if "Yas Marina" in tracks else 0)
    live = fit is not None and track in model_tracks
    sessions = sorted(set(preds.loc[preds.track == track, "session"])
                      | set(laps.loc[laps.track == track, "session"])
                      | ({"Race"} if live else set()))
    session = st.selectbox("Session", sessions,
                           index=sessions.index("Race") if "Race" in sessions else 0)

    # the forecast grid: the current line-up (drivers.csv), else everyone the model knows
    grid = list(drivers.driver) if len(drivers) else (fit["drivers"] if fit else [])
    if live and session == "Race":
        P = forecast.predict(fit, track, layouts, grid).assign(track=track, session=session)
    else:
        P = preds[(preds.track == track) & (preds.session == session)]

    drv_list = sorted(set(P.driver)
                      | set(laps.loc[(laps.track == track) & (laps.session == session), "driver"]))
    driver = st.selectbox("Your driver", drv_list,
                          index=drv_list.index("LEC") if "LEC" in drv_list else 0,
                          format_func=lambda d: f"{d} · {names.get(d, d)}")
    others = ["(none)"] + [d for d in drv_list if d != driver]
    compare = st.selectbox("Compare with", others,
                           format_func=lambda d: d if d == "(none)" else f"{d} · {names.get(d, d)}")
    compare = None if compare == "(none)" else compare
    threshold = st.slider("Flag a straight as 'at risk' above", 0.3, 0.8, 0.5, 0.05,
                          format="%.2f")
    st.caption("Lower = a more cautious energy plan (more straights flagged).")

    st.divider()
    if live and session == "Race":
        trained = str(fit["attrs"].get("created_at", ""))[:10]
        st.markdown("**Forecast: live from the model**")
        st.caption(f"Predicted just now for all {P.driver.nunique()} drivers. "
                   f"Model fitted {trained} on {fit['scaling']['rows']:,} straights from "
                   f"{len(fit['events'])} tracks, {len(fit['intercept']):,} posterior draws.")
        if P.get("new_driver", pd.Series(dtype=bool)).any():
            st.caption("Drivers the model has not seen get a wider range.")
    else:
        st.markdown("**Forecast: saved file**")
        st.caption("Using predictions.csv. Add the model files to use the live forecast.")

# slices used across the page (P, the forecast, is set in the sidebar)
Pd = P[P.driver == driver].copy()
TM = tmap[tmap.track == track]
L = laps[(laps.track == track) & (laps.session == session)]
W = weather[(weather.track == track) & (weather.session == session)]
TE = tele[(tele.track == track) & (tele.session == session)]

# the energy plan: one action per straight
if len(Pd):
    Pd["n"] = Pd.straight_id.astype(str).str.lstrip("S").astype(int)
    Pd = Pd.sort_values("n")
    Pd["action"] = ["protect" if p >= threshold else "watch" if p >= threshold - 0.2 else "free"
                    for p in Pd.prob_mean]
    protect = Pd[Pd.action == "protect"].sort_values("prob_mean", ascending=False)
    free = Pd[Pd.action == "free"]

# =============================================================================
# HEADER: who it's for, the problem, how to use it
# =============================================================================
ui.header("PRE-RACE ENERGY BRIEFING", track,
          f"{session} &nbsp;·&nbsp; {driver} ({teams.get(driver, '')})"
          + (" &nbsp;·&nbsp; live model forecast, whole grid" if live and session == "Race" else ""))
ui.audience_strip(
    who="F1 race engineers and strategists, the night before the race.",
    problem="In 2026, half the car's power is electric. On long straights the battery can run "
            "out (superclipping), costing lap time and inviting overtakes.",
    how="Pick your driver on the left. Then work through the tabs from 1 to 6. "
        "Tab 1 is your energy plan.",
)
ui.color_key()

if demo_files:
    st.warning("**Demo data on screen** for: " + ", ".join(demo_files) +
               ". Add your real CSVs to the `data/` folder to replace them.")

with st.expander("New to superclipping? Read this first (30 seconds)"):
    st.markdown(
        "**Superclipping** = the driver is flat out on the throttle, but the car **stops "
        "speeding up, or slows down**, because the battery has run out of energy to give.\n\n"
        "**Harvesting** = recharging the battery, mostly under braking and lifting in corners. "
        "Engineers plan *where* to harvest so there is charge left for the straights that matter.\n\n"
        "**Our rule:** throttle at 99% or more, with no speed gain for 4 readings in a row "
        "(about one second)."
    )

# =============================================================================
# KPI CARDS
# =============================================================================
trap = L.groupby("driver")["speed_trap_kph"].max().dropna() if len(L) else pd.Series(dtype=float)
k1, k2, k3, k4 = st.columns(4)
if len(Pd):
    worst = Pd.loc[Pd.prob_mean.idxmax()]
    drv_avg, field_avg = Pd.prob_mean.mean(), P.prob_mean.mean()
    diff = (drv_avg - field_avg) * 100
    with k1:
        ui.kpi_card("Straights to protect", f"{len(protect)}", icon="alert", tint="red",
                    unit=f"of {len(Pd)}", lead=True,
                    foot=ui.segments(list(Pd.action == "protect")),
                    caption=f"Above {threshold:.0%} chance, shown in lap order")
    with k2:
        ui.kpi_card("Highest-risk straight", worst.straight_id, icon="flag", tint="red",
                    badge=ui.pill(f"{worst.prob_mean:.0%}", "bad"),
                    foot=ui.progress(worst.prob_mean),
                    caption=(f"{worst.straight_length_m:,.0f} m long"
                             if "straight_length_m" in Pd else "Chance of superclipping"))
    with k3:
        kind = "neutral" if abs(diff) < 0.5 else ("good" if diff < 0 else "bad")
        ui.kpi_card("Avg. superclip chance", f"{drv_avg:.0%}", icon="battery", tint="red",
                    badge=ui.pill(f"{diff:+.0f} pts vs field", kind),
                    foot=ui.progress(drv_avg),
                    caption="Across all straights. Lower is better.")
else:
    for col, label, icon in [(k1, "Straights to protect", "alert"),
                             (k2, "Highest-risk straight", "flag"),
                             (k3, "Avg. superclip chance", "battery")]:
        with col:
            ui.kpi_card(label, "–", icon=icon, tint="red", lead=(col is k1),
                        caption="The forecast covers the race. Switch Session to Race.")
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
# THE STORY, ONE TAB PER STEP
# =============================================================================
tabs = st.tabs(["1 · Energy plan", "2 · Drivers & teams", "3 · On the lap",
                "4 · Can we trust it?", "5 · Race context", "6 · Takeaways", "About the data"])

# --- 1. Energy plan ------------------------------------------------------------
with tabs[0]:
    if not len(Pd):
        ui.section("STEP 1", "Where will the battery run out?",
                   f"The model forecast covers the race. Switch Session to Race to see the plan.")
    else:
        if len(protect):
            answer = (f"Protect {join_names(protect.straight_id)}: harvest energy before "
                      f"{'them' if len(protect) > 1 else 'it'}. "
                      + (f"Deploy freely on {join_names(free.straight_id)}." if len(free) else ""))
        else:
            answer = f"No straight is above {threshold:.0%}. The battery can be used to attack and defend."
        ui.section("STEP 1", f"Where will {driver} run out of battery?", answer)

        c1, c2 = st.columns([1, 1.15], gap="medium")
        with c1:
            if len(TM):
                show(charts.track_map(TM, Pd[["straight_id", "prob_mean"]]))
            else:
                st.info(f"No track map for {track} yet. Pull its OpenF1 data with "
                        f"fetch_openf1.py to see the map, speed traces and lap times.")
        with c2:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            ui.plan_table([{
                "straight": r.straight_id,
                "length": r.straight_length_m if "straight_length_m" in Pd else None,
                "chance": r.prob_mean, "low": r.prob_low, "high": r.prob_high,
                "action": r.action} for _, r in Pd.iterrows()])
            st.caption(f"Protect = at least {threshold:.0%} chance. Watch = within 20 points "
                       "below that. Range = the model's 90% likely range.")

        # how much do drivers differ, compared with how much straights differ?
        drv_spread = P.groupby("straight_id")["prob_mean"].agg(lambda s: s.max() - s.min()).mean() * 100
        str_spread = (Pd.prob_mean.max() - Pd.prob_mean.min()) * 100
        drv_txt = "less than 1 point" if drv_spread < 1 else f"about {drv_spread:.0f} points"
        if str_spread > drv_spread:
            specific = (f"Only partly. On the same straight, drivers differ by {drv_txt}. "
                        f"Between straights, the chance changes by {str_spread:.0f} points. "
                        "The track decides most of the plan.")
        else:
            specific = (f"Here, more than usual. Drivers differ by {drv_txt} on the same straight, "
                        f"while the straights differ by only {str_spread:.0f} points. "
                        "Check your driver's own row below.")
        ui.section("", f"Is this plan specific to {driver}?", specific)
        show(charts.driver_compare(P, driver, compare))

# --- 2. Drivers & teams -------------------------------------------------------
with tabs[1]:
    by_drv = analysis.clip_by_driver(TE, L, teams)
    if len(by_drv):
        team_avg = by_drv.groupby("team")["clip_m"].mean().sort_values(ascending=False)
        top_drv = by_drv.loc[by_drv.clip_m.idxmax()]
        ui.section("STEP 2", f"Who actually superclipped in the {session.lower()}?",
                   f"{team_avg.index[0]} lost the most distance to superclipping. "
                   f"{top_drv.driver} spent {top_drv.clip_m:.0f} m of his fastest lap superclipping. "
                   "Measured on every driver, with the same rule as the model.")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            show(charts.team_superclip(by_drv, driver, compare))
        with c2:
            show(charts.clip_vs_speed(by_drv, driver, compare))
        by_str = analysis.clip_by_straight(TE, TM)
        if len(by_str):
            worst_str = by_str.groupby("straight_id")["share"].mean().idxmax()
            ui.section("", "Which straights caught the field out?",
                       f"{worst_str} had the most superclipping across the grid. "
                       f"The diamond shows how {driver} compared.")
            show(charts.field_by_straight(by_str, driver, compare))
    else:
        ui.section("STEP 2", "Who actually superclipped?", "No lap traces for this session yet.")
    pace = analysis.team_pace(L, teams)
    if len(pace):
        my_team = teams.get(driver)
        gap = pace.set_index("team")["gap_s"].get(my_team)
        ui.section("", "How fast is each team over a full stint?",
                   f"{pace.iloc[0].team} had the best typical lap."
                   + (f" {my_team} was {gap:.2f} s per lap behind." if gap and gap > 0 else ""))
        show(charts.team_pace(pace, my_team))
        st.caption("Pit laps and laps more than 7% slower than a driver's usual pace are left out.")

# --- 3. On the lap ------------------------------------------------------------
with tabs[2]:
    ui.section("STEP 3", "What does superclipping look like on a real lap?",
               "The throttle stays at 100%, but the speed line goes flat or drops. "
               f"Red zones are where {driver} was superclipping.")
    a = TE[TE.driver == driver]
    b = TE[TE.driver == compare] if compare else None
    if len(a):
        show(charts.speed_trace(a, b, driver, compare))
    else:
        st.info("No lap trace for this driver yet.")
    if len(trap):
        ui.section("", "Does it cost top speed?",
                   "Often, yes. A car that runs out of battery tops out earlier, "
                   "so it sits lower in the speed trap.")
        show(charts.speed_trap(L, driver, compare))

# --- 4. Can we trust it? ------------------------------------------------------
with tabs[3]:
    C = check[check.track == track]
    if len(C):
        options = ["All drivers (average)"] + ([f"{driver} only"] if driver in set(C.driver) else [])
        who = st.radio("Show", options, horizontal=True)
        C = C if who.startswith("All") else C[C.driver == driver]
        agg = C.groupby("straight_id")[["prob_before", "prob_after", "actual_rate"]].mean().reset_index()
        # average miss per driver and straight (same as the notebook's "average error")
        miss_b = (C.prob_before - C.actual_rate).abs().mean() * 100
        miss_a = (C.prob_after - C.actual_rate).abs().mean() * 100
        better = miss_a - miss_b
        ui.section("STEP 4", "Can we trust the forecast?",
                   f"We hid {track} from the model, then checked it against the real race. "
                   f"With qualifying data, the average miss dropped from {miss_b:.0f} to "
                   f"{miss_a:.0f} points.")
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
            ui.kpi_card("Straights checked", f"{len(agg)}", icon="check", tint="gray",
                        caption="Compared with the actual race")
        show(charts.model_check(agg))
        st.caption("Hollow gray = forecast with no track data. Red = forecast after qualifying "
                   "(the one on tab 1). White diamond = what happened in the race.")
    else:
        ui.section("STEP 4", "Can we trust the forecast?",
                   f"No before/after check for {track}. The check was run for Abu Dhabi (Yas Marina).")

# --- 5. Race context ----------------------------------------------------------
with tabs[4]:
    ui.section("STEP 5", "What else shapes the energy plan?",
               "Pace, tyre strategy and temperature all change how hard a driver can push "
               "and how much energy they can harvest.")
    shown = [driver] + ([compare] if compare else [])
    if not len(L):
        st.info(f"No lap data for {track} yet. Pull it with fetch_openf1.py.")
    else:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            show(charts.lap_times(L, shown))
        with c2:
            if len(W):
                show(charts.conditions(W))
        show(charts.tyre_strategy(L, driver))
    st.caption("Tyre colors follow F1's own compound colors (red soft, yellow medium, white hard). "
               "They are the one exception to the color key.")

# --- 6. Takeaways -------------------------------------------------------------
with tabs[5]:
    ui.section("STEP 6", "What should the team take away?",
               "Three findings, and what to do with them before the race.")
    t1, t2, t3 = st.columns(3, gap="medium")
    with t1:
        if len(Pd) and "straight_length_m" in Pd:
            longest = Pd.loc[Pd.straight_length_m.idxmax()]
            shortest = Pd.loc[Pd.straight_length_m.idxmin()]
            ui.takeaway_card("FINDING 1", "Long straights drive the risk",
                             f"<b>{longest.straight_id}</b> ({longest.straight_length_m:,.0f} m) is at "
                             f"<b>{longest.prob_mean:.0%}</b>. <b>{shortest.straight_id}</b> "
                             f"({shortest.straight_length_m:,.0f} m) is at <b>{shortest.prob_mean:.0%}</b>. "
                             f"Across all races, every extra 100 m roughly doubled the odds "
                             f"(about {MODEL_FACTS['odds_per_100m']}x).")
        else:
            ui.takeaway_card("FINDING 1", "Long straights drive the risk",
                             f"Every extra 100 m of straight roughly doubled the odds of "
                             f"superclipping (about {MODEL_FACTS['odds_per_100m']}x).")
    with t2:
        txt = ("The track mattered more than the driver in the model.")
        if len(Pd):
            spread_txt = "less than 1 point" if drv_spread < 1 else f"about {drv_spread:.0f} points"
            if str_spread > drv_spread:
                txt = (f"Drivers differ by <b>{spread_txt}</b> on the same straight, "
                       f"but straights differ by <b>{str_spread:.0f} points</b>. "
                       "Plan by track first, then fine-tune by driver.")
            else:
                txt = (f"Across the season the track matters about four times more than the driver. "
                       f"At {track} every straight is similar (within <b>{str_spread:.0f} points</b>), "
                       f"so the driver differences (<b>{spread_txt}</b>) matter more here.")
        ui.takeaway_card("FINDING 2", "The track matters more than the driver", txt)
    with t3:
        C_all = check[check.track == track]
        if len(C_all):
            mb = (C_all.prob_before - C_all.actual_rate).abs().mean() * 100
            ma = (C_all.prob_after - C_all.actual_rate).abs().mean() * 100
            txt = (f"Adding practice and qualifying laps cut the average miss from "
                   f"<b>{mb:.0f}</b> to <b>{ma:.0f} points</b>. Re-run the forecast after "
                   "qualifying, every weekend.")
        else:
            txt = "Re-run the forecast after qualifying, once real laps from the track are in."
        ui.takeaway_card("FINDING 3", "Qualifying data sharpens the forecast", txt)

    ui.section("", f"The plan for {driver} at {track}", "")
    if len(Pd):
        steps = []
        if len(protect):
            steps.append(f"<b>Harvest before {join_names(protect.straight_id)}.</b> Lift and coast or "
                         "use extra regen in the corners leading onto "
                         f"{'them' if len(protect) > 1 else 'it'}.")
        watch = Pd[Pd.action == "watch"]
        if len(watch):
            steps.append(f"<b>Keep some charge for {join_names(watch.straight_id)}.</b> They are close "
                         "to the line, so don't spend the battery right before them.")
        if len(free):
            steps.append(f"<b>Deploy freely on {join_names(free.straight_id)}.</b> The battery should "
                         "last there, so use it to attack or defend.")
        steps.append("<b>Update after qualifying.</b> Load the new laps and check whether any straight "
                     "has crossed the 'protect' line.")
        st.markdown("".join(f"<p style='font-size:1.1rem;margin:.35rem 0'>{i}. {s}</p>"
                            for i, s in enumerate(steps, 1)), unsafe_allow_html=True)
    st.markdown(
        f"<p style='color:{theme.TEXT_2};margin-top:1rem'>Model at a glance: Bayesian hierarchical "
        f"logistic regression, trained on {MODEL_FACTS['races']} races of 2026 data. "
        f"{MODEL_FACTS['models_tested']} models were tested and all scored "
        f"{MODEL_FACTS['accuracy_low']}–{MODEL_FACTS['accuracy_high']}% accuracy. We chose the "
        "Bayesian model because it gives a separate estimate for each driver and track, "
        "with a range showing how sure it is.</p>", unsafe_allow_html=True)

# --- About the data (credibility + table view) --------------------------------
with tabs[6]:
    ui.section("CREDIBILITY", "Where the data comes from, and its limits",
               "Real 2026 race telemetry, a model trained on it, and the gaps you should know about.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Sources")
        st.markdown(
            "- **[OpenF1](https://openf1.org)**: a free, public API of official F1 timing and car "
            "data (speed, throttle, laps, tyres, weather). Widely used by F1 analysts.\n"
            f"- **{MODEL_FACTS['races']} races** of 2026 data (plus Abu Dhabi practice and "
            "qualifying in the newest fit). Bahrain and Saudi Arabia were "
            "cancelled this year, so they are missing.\n"
            "- **The model**: Bayesian hierarchical logistic regression, built in our machine "
            "learning class. It uses straight length, lap number, and a separate adjustment for "
            "each driver and each track.\n"
            "- **One row** = one straight, on one lap, for one driver."
        )
    with c2:
        st.markdown("#### Limits")
        st.markdown(
            "- **Sample rate:** car data arrives about 4 times per second, so very short "
            "superclips can be missed.\n"
            "- **Our own definition:** F1 does not publish one. We used 99%+ throttle with no "
            "speed gain for 4 readings in a row.\n"
            "- **Top speed looks similar:** a car can also stop gaining speed because of air drag, "
            "so some flags may be the car at its limit, not an empty battery.\n"
            "- **Distance is estimated** from speed × time, so laps come out 1–2% short.\n"
            "- **No refit on the fly:** the forecast runs live from the saved model fit. To learn "
            "from new races or this weekend's practice, re-fit first (about 40 minutes)."
        )
    st.markdown("#### Data tables")
    st.caption("Every chart's numbers, for anyone who prefers a table.")
    show_tbl = st.selectbox("Table", ["Predictions", "Laps", "Weather", "Model check"])
    df = {"Predictions": P, "Laps": L, "Weather": W,
          "Model check": check[check.track == track]}[show_tbl]
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download as CSV", df.to_csv(index=False),
                       f"{show_tbl.lower().replace(' ', '_')}_{track}.csv")
