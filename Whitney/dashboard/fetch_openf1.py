"""Pull real OpenF1 data into the CSVs the dashboard reads.

Makes:  data/laps.csv, data/weather.csv, data/drivers.csv,
        data/telemetry.csv, data/track_map.csv

Your model's output (predictions.csv, model_check.csv) comes from your
own notebook — see data/README.md.

Run (from the dashboard folder), one Grand Prix at a time:
    uv run python fetch_openf1.py --year 2026 --country "United Arab Emirates" --track "Yas Marina"
Run it again for other tracks; new rows are added, old rows for that track are replaced.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--country", required=True, help='e.g. "United Arab Emirates"')
    ap.add_argument("--track", required=True, help='label shown in the app, e.g. "Yas Marina"')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    all_laps, all_weather, all_tele, drivers, track_map = [], [], [], None, None

    for name in SESSIONS:
        sk = find_session(args.year, args.country, name)
        print(f"{name}: session_key {sk}")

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
            "track": args.track, "session": name, "driver": L.driver_number.map(code),
            "lap_number": L.lap_number, "lap_time_s": L.lap_duration,
            "compound": L.compound, "stint": L.stint, "speed_trap_kph": L.st_speed,
        }).dropna(subset=["lap_time_s"]))

        # --- weather ----------------------------------------------------------
        w = get("weather", f"session_key={sk}")
        w["date"] = pd.to_datetime(w["date"], format="ISO8601")
        all_weather.append(pd.DataFrame({
            "track": args.track, "session": name,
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
                "track": args.track, "session": name, "driver": code[dn],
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
                    track_map = pd.DataFrame({"track": args.track, "x": m.x, "y": m.y,
                                              "straight_id": m.straight_id,
                                              "distance_m": m.distance_m})
            print(f"    {code[dn]} done")

    save(pd.concat(all_laps), "laps.csv", args.track)
    save(pd.concat(all_weather), "weather.csv", args.track)
    save(pd.concat(all_tele), "telemetry.csv", args.track)
    if track_map is not None:
        save(track_map, "track_map.csv", args.track)
    drivers[["driver", "full_name", "team"]].to_csv(OUT / "drivers.csv", index=False)
    print("Done. IMPORTANT: check that the S1, S2... labels in track_map.csv match the "
          "straight IDs in your predictions.csv.")


if __name__ == "__main__":
    main()
