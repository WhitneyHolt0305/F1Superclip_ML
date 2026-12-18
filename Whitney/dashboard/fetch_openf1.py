"""Pull real OpenF1 data into the CSVs the dashboard reads.

Makes:  data/laps.csv, data/weather.csv, data/drivers.csv,
        data/telemetry.csv, data/track_map.csv

Your model's output (predictions.csv, model_check.csv) comes from your
own notebook — see data/README.md.

Run (from the dashboard folder):
    uv run python fetch_openf1.py --all                      # every 2026 race weekend (~5 min each)
    uv run python fetch_openf1.py --year 2026 --country "Italy" --track "Monza"   # just one
Re-running --all skips tracks you already have; new rows replace that track's old rows.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://api.openf1.org/v1"
OUT = Path(__file__).parent / "data"
SESSIONS = ["Qualifying", "Race"]
MIN_STRAIGHT_M = 300      # flat-out stretch at least this long = a "straight"


def get(endpoint: str, query: str) -> pd.DataFrame:
    """Call OpenF1 slowly enough to stay under its rate limit (about 30 calls a minute)."""
    url = f"{BASE}/{endpoint}?{query}"
    for attempt in range(8):
        r = requests.get(url, timeout=60)
        if r.status_code == 429:               # too many requests: wait longer each time
            wait = int(r.headers.get("Retry-After", 0)) or 10 * (attempt + 1)
            print(f"    rate-limited, waiting {wait}s...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        time.sleep(2.1)                        # stay under ~30 calls per minute
        return pd.DataFrame(r.json())
    raise RuntimeError(f"OpenF1 kept rate-limiting: {url}")


def ts(x) -> str:
    """OpenF1 date filter format (UTC, no timezone, so no '+' in the URL)."""
    return pd.Timestamp(x).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f")


def find_session(year, country, name) -> int:
    s = get("sessions", f"year={year}&country_name={country}&session_name={name}")
    if s.empty:
        raise SystemExit(f"No '{name}' session found for {country} {year}.")
    return int(s.iloc[-1]["session_key"])


def lap_window(laps, driver_number):
    """Start and end time of a driver's fastest lap."""
    d = laps[(laps.driver_number == driver_number) & laps.lap_duration.notna()]
    if d.empty:
        return None
    best = d.loc[d.lap_duration.idxmin()]
    start = pd.Timestamp(best.date_start)
    return start, start + pd.to_timedelta(float(best.lap_duration), unit="s")


def tag_superclip(car: pd.DataFrame) -> pd.DataFrame:
    """Add distance + our superclip rule: throttle >= 99% and speed not rising."""
    car = car.sort_values("date").copy()
    car["date"] = pd.to_datetime(car["date"], format="ISO8601").astype("datetime64[ns, UTC]")
    dt = car["date"].diff().dt.total_seconds().fillna(0)
    car["distance_m"] = (car["speed"] / 3.6 * dt).cumsum().round(1)
    speed_change = car["speed"].rolling(3, center=True, min_periods=1).mean().diff()
    car["superclip"] = ((car["throttle"] >= 99) & (speed_change <= 0)).astype(int)
    return car


def label_straights(car: pd.DataFrame) -> pd.Series:
    """Number each long flat-out stretch S1, S2, ... in lap order."""
    flat = car["throttle"] >= 99
    run = (flat != flat.shift()).cumsum()
    labels = pd.Series(None, index=car.index, dtype=object)
    n = 0
    for _, g in car[flat].groupby(run[flat]):
        if g["distance_m"].iloc[-1] - g["distance_m"].iloc[0] >= MIN_STRAIGHT_M:
            n += 1
            labels.loc[g.index] = f"S{n}"
    return labels


def save(df: pd.DataFrame, file: str, track: str):
    """Replace this track's rows in the CSV (keep other tracks)."""
    path = OUT / file
    if path.exists() and "track" in df.columns:
        old = pd.read_csv(path)
        df = pd.concat([old[old.track != track], df], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"  saved {file} ({len(df):,} rows)")


def fetch_track(label: str, keys: dict[str, int]) -> pd.DataFrame | None:
    """Pull one track's sessions (e.g. {"Qualifying": 11432, "Race": 11436}) into the CSVs.
    Returns that weekend's drivers."""
    all_laps, all_weather, all_tele, drivers, track_map = [], [], [], None, None

    for name, sk in keys.items():
        print(f"{label} {name}: session_key {sk}")

        drv = get("drivers", f"session_key={sk}")[["driver_number", "name_acronym", "full_name", "team_name"]]
        code = dict(zip(drv.driver_number, drv.name_acronym))
        if drivers is None:
            drivers = drv.rename(columns={"name_acronym": "driver", "team_name": "team"})

        # --- laps + tyres ---------------------------------------------------
        laps = get("laps", f"session_key={sk}")
        stints = get("stints", f"session_key={sk}")
        rows = []
        for _, s in stints.iterrows():
            lap_end = s.lap_end if pd.notna(s.lap_end) else laps.lap_number.max()
            for lap in range(int(s.lap_start), int(lap_end) + 1):
                rows.append({"driver_number": s.driver_number, "lap_number": lap,
                             "compound": s.compound, "stint": s.stint_number})
        L = laps.merge(pd.DataFrame(rows), on=["driver_number", "lap_number"], how="left")
        all_laps.append(pd.DataFrame({
            "track": label, "session": name, "driver": L.driver_number.map(code),
            "lap_number": L.lap_number, "lap_time_s": L.lap_duration,
            "compound": L.compound, "stint": L.stint, "speed_trap_kph": L.st_speed,
        }).dropna(subset=["lap_time_s"]))

        # --- weather ----------------------------------------------------------
        w = get("weather", f"session_key={sk}")
        w["date"] = pd.to_datetime(w["date"], format="ISO8601")
        all_weather.append(pd.DataFrame({
            "track": label, "session": name,
            "minute": ((w.date - w.date.min()).dt.total_seconds() / 60).round(1),
            "air_temp_c": w.air_temperature, "track_temp_c": w.track_temperature,
            "rainfall": w.rainfall,
        }))

        # --- fastest-lap telemetry for each driver ----------------------------
        for dn in drv.driver_number:
            win = lap_window(laps, dn)
            if win is None:
                continue
            q = f"session_key={sk}&driver_number={dn}&date>={ts(win[0])}&date<={ts(win[1])}"
            try:
                car = get("car_data", q)
            except RuntimeError:
                print(f"    {code[dn]} skipped (OpenF1 busy) — run again later to fill in")
                continue
            if car.empty:
                continue
            car = tag_superclip(car)
            all_tele.append(pd.DataFrame({
                "track": label, "session": name, "driver": code[dn],
                "distance_m": car.distance_m, "speed_kph": car.speed,
                "throttle_pct": car.throttle, "superclip": car.superclip,
            }))

            # track outline: built once, from the first good qualifying lap
            if track_map is None:
                loc = get("location", q)
                if not loc.empty:
                    loc["date"] = pd.to_datetime(loc["date"], format="ISO8601").astype("datetime64[ns, UTC]")
                    car["straight_id"] = label_straights(car)
                    m = pd.merge_asof(loc.sort_values("date"),
                                      car[["date", "distance_m", "straight_id"]],
                                      on="date", direction="nearest")
                    track_map = pd.DataFrame({"track": label, "x": m.x, "y": m.y,
                                              "straight_id": m.straight_id,
                                              "distance_m": m.distance_m})
            print(f"    {code[dn]} done")

    save(pd.concat(all_laps), "laps.csv", label)
    save(pd.concat(all_weather), "weather.csv", label)
    save(pd.concat(all_tele), "telemetry.csv", label)
    if track_map is not None:
        save(track_map, "track_map.csv", label)
    if track_map is not None:
        relabel_with_model(label)
    return drivers


def relabel_with_model(label: str):
    """Label the map's straights S1, S2... the way the MODEL numbers them,
    so the map, the energy plan and the forecast all talk about the same straight."""
    try:
        import forecast
    except ImportError:
        return
    folder = forecast.model_dir()
    if folder is None:
        return
    layouts = forecast.track_straights(folder)
    event = forecast.EVENT_ALIASES.get(label, label)
    st = layouts[layouts.event == event]
    if st.empty:
        print(f"  (no model layout for {label}; kept the script's own straight labels)")
        return
    path = OUT / "track_map.csv"
    tm = pd.read_csv(path)
    mine = tm["track"] == label
    tm.loc[mine, "straight_id"] = None
    for _, s in st.iterrows():
        on = mine & tm["distance_m"].between(s.start_m, s.start_m + s.straight_m)
        tm.loc[on, "straight_id"] = f"S{int(s.straight_num)}"
    tm.to_csv(path, index=False)
    print(f"  track map labelled with the model's {len(st)} straights")


def weekend_keys(year: int) -> list[dict]:
    """Every finished race weekend that year: label, date, and its Qualifying + Race keys."""
    s = get("sessions", f"year={year}")
    s["date_start"] = pd.to_datetime(s["date_start"], format="ISO8601", utc=True)
    s = s[s["date_start"] < pd.Timestamp.now(tz="UTC")]
    if "is_cancelled" in s:
        s = s[~s["is_cancelled"].fillna(False).astype(bool)]
    try:
        import forecast
        back = {v: k for k, v in forecast.EVENT_ALIASES.items()}
    except ImportError:
        back = {}
    out = []
    for _, g in s.groupby("meeting_key"):
        race = g[g.session_name == "Race"]
        quali = g[g.session_name == "Qualifying"]
        if race.empty:
            continue
        keys = {}
        if len(quali):
            keys["Qualifying"] = int(quali.session_key.iloc[-1])
        keys["Race"] = int(race.session_key.iloc[-1])
        circuit = race.circuit_short_name.iloc[-1]
        out.append({"label": back.get(circuit, circuit), "date": race.date_start.iloc[-1], "keys": keys})
    return sorted(out, key=lambda w: w["date"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--all", action="store_true",
                    help="every finished race weekend that year (skips tracks you already have)")
    ap.add_argument("--refresh", action="store_true", help="with --all: re-pull tracks you already have")
    ap.add_argument("--country", help='one track by country, e.g. "United Arab Emirates"')
    ap.add_argument("--track", help='label shown in the app, e.g. "Yas Marina"')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.all:
        weekends = weekend_keys(args.year)
        tele = OUT / "telemetry.csv"
        have = set(pd.read_csv(tele, usecols=["track"]).track) if tele.exists() else set()
        todo = [w for w in weekends if args.refresh or w["label"] not in have]
        print(f"{len(weekends)} race weekends in {args.year}; {len(todo)} to pull "
              f"(about {5 * len(todo)} min). Stop any time: re-running skips finished tracks.\n")
        latest_drivers = None
        for i, w in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {w['label']}")
            try:
                d = fetch_track(w["label"], w["keys"])
                if d is not None:
                    latest_drivers = d          # weekends run oldest -> newest
            except Exception as e:              # one bad weekend should not stop the rest
                print(f"  skipped {w['label']}: {e}")
        if latest_drivers is not None and todo[-1] is weekends[-1]:   # newest weekend = current line-up
            latest_drivers[["driver", "full_name", "team"]].to_csv(OUT / "drivers.csv", index=False)
        print("\nDone. Reload the dashboard.")
        return

    if not (args.country and args.track):
        ap.error("use --all, or give both --country and --track")
    keys = {name: find_session(args.year, args.country, name) for name in SESSIONS}
    drivers = fetch_track(args.track, keys)
    drivers[["driver", "full_name", "team"]].to_csv(OUT / "drivers.csv", index=False)
    print("Done. Reload the dashboard.")


if __name__ == "__main__":
    main()
