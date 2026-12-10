"""Loads the dashboard's data.

Each table is read from a CSV in the `data/` folder. If a CSV is missing,
the app makes DEMO data instead, so the dashboard always runs.
The app shows a banner whenever demo data is on screen.

See data/README.md for the exact columns each CSV needs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from analysis import tag_superclip

DATA_DIR = Path(__file__).parent / "data"

# Which CSV feeds which part of the dashboard
FILES = {
    "predictions": "predictions.csv",   # your Bayesian model output (main view)
    "track_map": "track_map.csv",       # x/y outline of each track + straight IDs
    "telemetry": "telemetry.csv",       # speed + throttle along one lap
    "laps": "laps.csv",                 # lap times, tyres, speed trap
    "weather": "weather.csv",           # air + track temperature
    "model_check": "model_check.csv",   # Abu Dhabi before / after / actual
    "drivers": "drivers.csv",           # driver code, full name, team
}


def load_all():
    """Return (tables, list_of_tables_that_are_demo).

    Passing the files' last-changed times means the app reloads by itself
    whenever a CSV is added or updated (no restart needed).
    """
    stamps = tuple((DATA_DIR / f).stat().st_mtime if (DATA_DIR / f).exists() else 0
                   for f in FILES.values())
    return _load_all(stamps)


@st.cache_data
def _load_all(stamps):
    """The real loader (cached until a file changes)."""
    tables, demo_used = {}, []
    demo = None
    for name, file in FILES.items():
        path = DATA_DIR / file
        if path.exists():
            tables[name] = pd.read_csv(path)
        else:
            if demo is None:
                demo = make_demo_data()
            tables[name] = demo[name]
            demo_used.append(file)
    # use the model's superclip rule on every lap trace, so all views agree
    tables["telemetry"] = tag_superclip(tables["telemetry"])
    return tables, demo_used


# =============================================================================
# DEMO DATA  (made-up numbers so the layout can be built and tested)
# =============================================================================

DEMO_DRIVERS = [
    ("VER", "Max Verstappen", "Red Bull"), ("HAD", "Isack Hadjar", "Red Bull"),
    ("NOR", "Lando Norris", "McLaren"), ("PIA", "Oscar Piastri", "McLaren"),
    ("LEC", "Charles Leclerc", "Ferrari"), ("HAM", "Lewis Hamilton", "Ferrari"),
    ("RUS", "George Russell", "Mercedes"), ("ANT", "Kimi Antonelli", "Mercedes"),
    ("ALO", "Fernando Alonso", "Aston Martin"), ("STR", "Lance Stroll", "Aston Martin"),
    ("ALB", "Alex Albon", "Williams"), ("SAI", "Carlos Sainz", "Williams"),
    ("GAS", "Pierre Gasly", "Alpine"), ("COL", "Franco Colapinto", "Alpine"),
    ("OCO", "Esteban Ocon", "Haas"), ("BEA", "Oliver Bearman", "Haas"),
    ("LAW", "Liam Lawson", "Racing Bulls"), ("LIN", "Arvid Lindblad", "Racing Bulls"),
    ("HUL", "Nico Hulkenberg", "Audi"), ("BOR", "Gabriel Bortoleto", "Audi"),
    ("PER", "Sergio Perez", "Cadillac"), ("BOT", "Valtteri Bottas", "Cadillac"),
]

# Simple made-up track outlines (corner points, in metres). Not real layouts.
DEMO_TRACKS = {
    "Yas Marina": [(0, 0), (1200, 0), (1350, 300), (900, 450), (900, 900),
                   (1500, 1100), (1450, 1500), (300, 1500), (-150, 900), (-100, 300)],
    "Monza": [(0, 0), (1700, 0), (1850, 250), (1700, 700), (900, 800),
              (300, 1200), (-200, 1000), (-250, 400)],
    "Las Vegas": [(0, 0), (1900, 0), (2000, 250), (1300, 400), (1250, 800),
                  (100, 800), (-100, 500), (-50, 150)],
}
SESSIONS = ["Qualifying", "Race"]


def _track_points(corners, step=10.0):
    """Turn corner points into a dotted outline and label the straights."""
    rows, sid = [], 0
    pts = corners + [corners[0]]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        length = float(np.hypot(x1 - x0, y1 - y0))
        n = max(int(length // step), 2)
        is_straight = length >= 500          # long edges count as straights
        if is_straight:
            sid += 1
        for t in np.linspace(0, 1, n, endpoint=False):
            # first/last 15% of each edge is treated as corner (braking/turn)
            on_straight = is_straight and 0.15 <= t <= 0.85
            rows.append({
                "x": x0 + t * (x1 - x0),
                "y": y0 + t * (y1 - y0),
                "straight_id": f"S{sid}" if on_straight else None,
            })
    df = pd.DataFrame(rows)
    seg = np.hypot(df["x"].diff().fillna(0), df["y"].diff().fillna(0))
    df["distance_m"] = seg.cumsum()
    return df


def _lap_trace(tm, deploy_m, rng):
    """Very simple physics: speed + throttle for one lap on a demo track."""
    ds = tm["distance_m"].diff().fillna(0).to_numpy()
    on_str = tm["straight_id"].notna().to_numpy()
    n = len(tm)
    # each corner section gets its own speed (slow hairpin vs fast sweep)
    runs = np.cumsum(np.r_[0, on_str[1:] != on_str[:-1]])
    corner_v = {r: rng.uniform(95, 230) for r in np.unique(runs)}
    target = np.where(on_str, 345.0, [corner_v[r] for r in runs])

    v = np.empty(n)
    thr = np.empty(n)
    clip = np.zeros(n, dtype=bool)
    v[0] = 150.0
    into_straight = 0.0
    for i in range(1, n):
        into_straight = into_straight + ds[i] if on_str[i] else 0.0
        if on_str[i] and into_straight > deploy_m:
            # battery has run low: flat out, but the car slows down
            v[i] = max(v[i - 1] - 0.012 * ds[i], 285.0)
            thr[i] = 100.0
            clip[i] = True
        elif v[i - 1] < target[i]:
            accel = 0.10 * (1 - v[i - 1] / 360.0) * ds[i] * 10
            v[i] = min(v[i - 1] + accel, target[i])
            thr[i] = 100.0 if on_str[i] else 65.0
        else:
            v[i] = target[i]
            thr[i] = 100.0 if on_str[i] else 55.0
    # braking pass (backwards): you can only slow down so fast
    for i in range(n - 2, -1, -1):
        limit = v[i + 1] + 0.30 * ds[i + 1] * 10
        if v[i] > limit:
            v[i] = limit
            thr[i] = 0.0
            clip[i] = False
    v += rng.normal(0, 0.6, n)
    return v.round(1), thr, clip.astype(int)


def make_demo_data(seed=7):
    rng = np.random.default_rng(seed)
    drivers = pd.DataFrame(DEMO_DRIVERS, columns=["driver", "full_name", "team"])
    team_fx = {t: rng.normal(0, 0.6) for t in drivers["team"].unique()}
    drv_fx = {d: rng.normal(0, 0.25) for d in drivers["driver"]}

    maps, preds, tele, laps, weather, check = [], [], [], [], [], []

    for track, corners in DEMO_TRACKS.items():
        tm = _track_points(corners)
        tm.insert(0, "track", track)
        maps.append(tm)

        # straight length drives the base chance of superclipping
        lengths = tm.dropna(subset=["straight_id"]).groupby("straight_id")["distance_m"] \
                    .agg(lambda s: s.max() - s.min())

        for session in SESSIONS:
            sess_fx = 0.35 if session == "Qualifying" else 0.0
            for _, d in drivers.iterrows():
                for sid, length in lengths.items():
                    logit = (-2.3 + length / 380 + sess_fx
                             + team_fx[d.team] + drv_fx[d.driver])
                    half = rng.uniform(0.35, 0.8)  # interval width on logit scale
                    p = lambda z: 1 / (1 + np.exp(-z))
                    preds.append({
                        "track": track, "session": session, "driver": d.driver,
                        "straight_id": sid, "straight_length_m": round(length),
                        "prob_mean": p(logit), "prob_low": p(logit - half),
                        "prob_high": p(logit + half),
                    })

                # one fastest-lap trace per driver
                deploy = 380 - 120 * (team_fx[d.team] + drv_fx[d.driver]) + rng.normal(0, 30)
                v, thr, clip = _lap_trace(tm, max(deploy, 200), rng)
                tele.append(pd.DataFrame({
                    "track": track, "session": session, "driver": d.driver,
                    "distance_m": tm["distance_m"].round(1), "speed_kph": v,
                    "throttle_pct": thr, "superclip": clip,
                }))

                # lap-by-lap data
                n_laps = 12 if session == "Qualifying" else 57
                pit = rng.integers(18, 28)
                base = 84.0 + rng.normal(0, 0.4) - team_fx[d.team] * 0.6
                for lap in range(1, n_laps + 1):
                    if session == "Qualifying":
                        compound, stint, age = "SOFT", (lap - 1) // 3 + 1, (lap - 1) % 3
                    else:
                        stint = 1 if lap <= pit else 2
                        compound = "MEDIUM" if stint == 1 else "HARD"
                        age = lap if stint == 1 else lap - pit
                    deg = 0.07 if compound == "MEDIUM" else 0.04 if compound == "HARD" else 0.25
                    fuel = -0.055 * lap if session == "Race" else 0
                    lt = base + deg * age + fuel + rng.normal(0, 0.25)
                    if session == "Race" and lap == pit:
                        lt += 21.0                      # pit stop lap
                    laps.append({
                        "track": track, "session": session, "driver": d.driver,
                        "lap_number": lap, "lap_time_s": round(lt, 3),
                        "compound": compound, "stint": stint,
                        "speed_trap_kph": round(330 + 6 * team_fx[d.team]
                                                + rng.normal(0, 2.5), 1),
                    })

            # weather across the session
            mins = np.arange(0, 61 if session == "Qualifying" else 101)
            air0, trk0 = rng.uniform(24, 30), rng.uniform(32, 42)
            weather.append(pd.DataFrame({
                "track": track, "session": session, "minute": mins,
                "air_temp_c": (air0 - 0.02 * mins + rng.normal(0, 0.15, len(mins))).round(1),
                "track_temp_c": (trk0 - 0.07 * mins + rng.normal(0, 0.3, len(mins))).round(1),
                "rainfall": 0,
            }))

    preds = pd.DataFrame(preds)

    # Abu Dhabi model check: guess before (no track data), after quali, actual race
    yas = preds[(preds.track == "Yas Marina") & (preds.session == "Race")]
    for _, r in yas.iterrows():
        actual = np.clip(r.prob_mean + rng.normal(0, 0.07), 0, 1)
        check.append({
            "track": "Yas Marina", "driver": r.driver, "straight_id": r.straight_id,
            "prob_before": np.clip(0.45 + rng.normal(0, 0.10), 0, 1),
            "prob_after": np.clip(r.prob_mean + rng.normal(0, 0.04), 0, 1),
            "actual_rate": actual,
        })

    return {
        "predictions": preds,
        "track_map": pd.concat(maps, ignore_index=True),
        "telemetry": pd.concat(tele, ignore_index=True),
        "laps": pd.DataFrame(laps),
        "weather": pd.concat(weather, ignore_index=True),
        "model_check": pd.DataFrame(check),
        "drivers": drivers,
    }
