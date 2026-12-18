"""Re-fit the superclipping model on the newest data, so the dashboard's forecast is current.

What it does:
  1. Pulls every race from OpenF1 that is not downloaded yet (all years in --years).
  2. Optionally pulls practice + qualifying for this weekend's track (--weekend).
  3. Re-fits the group's Bayesian model (same formula and priors as the notebook)
     on ALL of that data. No test split: this fit is for forecasting, not for scoring.
  4. Saves  bayes_fit_latest_<date>.nc  (+ its scaling file) next to the other fits.
     The dashboard picks it up automatically as "Latest update".

Run from the dashboard folder:
  uv run python update_model.py --weekend "Yas Marina"            # race weekend: newest races + this weekend
  uv run python update_model.py --weekend "Yas Marina" --quick    # faster fit (~4x quicker, a bit less precise)
  uv run python update_model.py --no-pull                         # re-fit on what is already downloaded
  uv run python update_model.py --years 2026 2027 --weekend "Yas" # e.g. Abu Dhabi 2027, learning from both seasons

Typical time: downloading a new race ~1-2 min; the full fit ~45 min (4 chains, one at a
time, like the notebook); --quick ~10-15 min. Downloads are saved as they finish, so a stopped run loses nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import polars as pl

import forecast

# ---- Settings: identical to the group's notebook (PredictSuperclipping.qmd) ----
BASE = "https://api.openf1.org/v1"
FULL_THROTTLE = 99        # throttle % that counts as "flat out"
MIN_STRAIGHT_M = 200      # shortest flat-out stretch that counts as a straight
CLIP_READINGS = 4         # readings in a row with no speed gain = superclip
MAX_STRAIGHT_M = 2000     # longer "straights" are telemetry gaps
PAUSE = 1.0               # seconds between downloads (OpenF1 rate limit)
FMT = "%Y-%m-%dT%H:%M:%S%.f%z"
WEEKEND_SESSIONS = {"Practice 1", "Practice 2", "Practice 3", "Qualifying",
                    "Sprint Qualifying", "Sprint Shootout", "Sprint"}

FORMULA = "superclip ~ straight_m_z + lap_z + (1|driver) + (1|event)"
MODEL_COLUMNS = ["superclip", "straight_m", "lap", "driver", "event", "session"]


def priors():
    import bambi as bmb
    return {
        "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
        "straight_m_z": bmb.Prior("Normal", mu=0, sigma=0.75),
        "lap_z": bmb.Prior("Normal", mu=0, sigma=0.75),
        "1|driver": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.5)),
        "1|event": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
    }


# =============================================================================
# 1. OpenF1 download (the notebook's functions, unchanged in behaviour)
# =============================================================================
def get_openf1(endpoint: str, tries: int = 6) -> pl.DataFrame:
    for attempt in range(tries):
        try:
            with urlopen(f"{BASE}/{endpoint}", timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))
            time.sleep(PAUSE)
            return pl.DataFrame(data)
        except HTTPError as e:
            if e.code == 404:
                return pl.DataFrame()
            if e.code == 429:                      # too many requests: wait, then retry
                time.sleep(10 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Gave up after {tries} tries: {endpoint}")


def get_driver_laps(key: int, num: int) -> pl.DataFrame | None:
    """One driver's session: telemetry matched to laps, plus distance along each lap."""
    car = get_openf1(f"car_data?session_key={key}&driver_number={num}")
    laps = get_openf1(f"laps?session_key={key}&driver_number={num}")
    if car.is_empty() or laps.is_empty():
        return None
    car = car.with_columns(pl.col("date").cast(pl.String).str.to_datetime(FMT, time_zone="UTC"))
    laps_ok = (laps
        .filter(pl.col("lap_duration").is_not_null() & pl.col("date_start").is_not_null())
        .with_columns(pl.col("date_start").cast(pl.String).str.to_datetime(FMT, time_zone="UTC"))
        .with_columns(lap_end=pl.col("date_start")
                      + pl.duration(milliseconds=(pl.col("lap_duration") * 1000).cast(pl.Int64)))
        .select("lap_number", "date_start", "lap_end", "is_pit_out_lap")
        .sort("date_start"))
    if laps_ok.is_empty():
        return None
    car_laps = (car.sort("date")
        .join_asof(laps_ok, left_on="date", right_on="date_start", strategy="backward")
        .filter(pl.col("date") < pl.col("lap_end"))
        .with_columns(secs=pl.col("date").diff().over("lap_number")
                      .dt.total_milliseconds().fill_null(0) / 1000)
        .with_columns(distance=(pl.col("speed") / 3.6 * pl.col("secs")).cum_sum().over("lap_number")))
    return car_laps.select("date", "lap_number", "is_pit_out_lap", "distance",
                           "speed", "throttle", "brake", "n_gear", "rpm")


def find_straights(car_laps: pl.DataFrame) -> pl.DataFrame:
    """Flat-out stretches of 200 m+, flagged as superclip if speed stalls for 4 readings."""
    df = (car_laps.sort("lap_number", "date")
        .with_columns(flat=pl.col("throttle") >= FULL_THROTTLE)
        .with_columns(run_id=(pl.col("flat") != pl.col("flat").shift(1))
                      .fill_null(True).cum_sum().over("lap_number"))
        .filter(pl.col("flat"))
        .with_columns(not_rising=(pl.col("speed").diff() <= 0)
                      .fill_null(False).over("lap_number", "run_id"))
        .with_columns(stall_id=(pl.col("not_rising") != pl.col("not_rising").shift(1))
                      .fill_null(True).cum_sum().over("lap_number", "run_id"))
        .with_columns(stall_len=pl.when(pl.col("not_rising"))
                      .then(pl.len().over("lap_number", "run_id", "stall_id")).otherwise(0)))
    return (df.group_by("lap_number", "run_id")
        .agg(pit_out_lap=pl.col("is_pit_out_lap").first(),
             start_m=pl.col("distance").first(),
             length_m=pl.col("distance").last() - pl.col("distance").first(),
             entry_speed=pl.col("speed").first(), max_speed=pl.col("speed").max(),
             exit_speed=pl.col("speed").last(), longest_stall=pl.col("stall_len").max())
        .filter(pl.col("length_m") >= MIN_STRAIGHT_M)
        .with_columns(superclip=(pl.col("longest_stall") >= CLIP_READINGS).cast(pl.Int8))
        .sort("lap_number", "start_m")
        .with_columns(straight_num=pl.int_range(1, pl.len() + 1).over("lap_number"))
        .drop("run_id"))


def pull_session(key: int, session_name: str, track: str, year: int) -> pl.DataFrame:
    """Every driver in one session -> straights table (empty if nothing came back)."""
    drivers = get_openf1(f"drivers?session_key={key}")
    results = []
    for d in drivers.iter_rows(named=True):
        try:
            car_laps = get_driver_laps(key, d["driver_number"])
            if car_laps is None:
                continue
            results.append(find_straights(car_laps).with_columns(
                session_key=pl.lit(key), circuit=pl.lit(track),
                driver_number=pl.lit(d["driver_number"]), driver=pl.lit(d["name_acronym"]),
                team=pl.lit(d["team_name"]), session=pl.lit(session_name), year=pl.lit(year)))
        except Exception as e:                                   # one bad driver: skip, keep going
            print(f"    problem with driver {d['driver_number']}: {e}")
    return pl.concat(results, how="vertical_relaxed") if results else pl.DataFrame()


def past_sessions(year: int) -> pl.DataFrame:
    s = get_openf1(f"sessions?year={year}")
    if s.is_empty():
        return s
    s = s.with_columns(pl.col("date_start").cast(pl.String).str.to_datetime(FMT, time_zone="UTC"))
    s = s.filter(pl.col("date_start") < datetime.now(timezone.utc))
    if "is_cancelled" in s.columns:
        s = s.filter(~pl.col("is_cancelled").fill_null(False))
    return s


def download(folder: Path, years: list[int], weekend: str | None):
    raw, wk = folder / "raw", folder / "weekend"
    raw.mkdir(exist_ok=True)
    wk.mkdir(exist_ok=True)
    have = {p.stem.split("_")[-1] for p in raw.glob("straights_*.parquet")}
    have |= {p.stem.split("_")[-1] for p in wk.glob("straights_*.parquet")}

    for year in years:
        sessions = past_sessions(year)
        if sessions.is_empty():
            print(f"{year}: no sessions on OpenF1 yet.")
            continue
        races = sessions.filter(pl.col("session_name") == "Race")
        for r in races.iter_rows(named=True):
            if str(r["session_key"]) in have:
                continue
            print(f"{year} race: pulling {r['circuit_short_name']}...")
            out = pull_session(r["session_key"], "Race", r["circuit_short_name"], year)
            if out.height:
                out.write_parquet(raw / f"straights_{r['session_key']}.parquet")   # saved as it finishes

        if weekend:
            wk_sessions = sessions.filter(
                pl.col("circuit_short_name").str.to_lowercase().str.contains(weekend.lower().split()[0])
                & pl.col("session_name").is_in(list(WEEKEND_SESSIONS)))
            for s in wk_sessions.iter_rows(named=True):
                if str(s["session_key"]) in have:
                    continue
                print(f"{year} weekend: pulling {s['circuit_short_name']} {s['session_name']}...")
                out = pull_session(s["session_key"], s["session_name"], s["circuit_short_name"], year)
                if out.height:
                    out.write_parquet(wk / f"straights_{s['session_key']}.parquet")


# =============================================================================
# 2. Build the training table from everything downloaded
# =============================================================================
def training_rows(folder: Path, weekend: str | None) -> pd.DataFrame:
    frames = []
    for p in sorted((folder / "raw").glob("straights_*.parquet")):
        df = pl.read_parquet(p)
        if "session" not in df.columns:
            df = df.with_columns(session=pl.lit("Race"))
        frames.append(df)

    # the group's saved Abu Dhabi 2026 files (from before this script existed)
    proc = folder / "processed"
    keys = {int(k) for f in frames for k in f["session_key"].unique().to_list()}
    yas_race = proc / "yas_race_2026.parquet"
    if yas_race.exists():
        df = pl.read_parquet(yas_race)
        if not set(df["session_key"].unique().to_list()) & keys:
            frames.append(df.with_columns(session=pl.lit("Race")))

    if weekend:
        for p in sorted((folder / "weekend").glob("straights_*.parquet")):
            frames.append(pl.read_parquet(p))
        old = proc / "yas_practice_quali_2026.parquet"
        if old.exists() and "yas" in weekend.lower():
            df = pl.read_parquet(old)
            have = {int(k) for f in frames for k in f["session_key"].unique().to_list()}
            if not set(df["session_key"].unique().to_list()) & have:
                frames.append(df)

    cols_needed = ["lap_number", "pit_out_lap", "start_m", "length_m", "superclip", "straight_num",
                   "session_key", "circuit", "driver", "team", "session"]
    data = pl.concat([f.select([c for c in cols_needed if c in f.columns]) for f in frames],
                     how="diagonal_relaxed")
    data = (data.unique(subset=["session_key", "driver", "lap_number", "start_m"])
                .with_columns(event=pl.col("circuit"), lap=pl.col("lap_number"),
                              straight_m=pl.col("length_m"))
                .filter(pl.col("straight_m") <= MAX_STRAIGHT_M))
    data.write_parquet(proc / "straights_latest.parquet")        # the dashboard reads track layouts here
    return forecast.clean(data.to_pandas(), MODEL_COLUMNS)


# =============================================================================
# 3. Fit and save
# =============================================================================
def fit_and_save(folder: Path, rows: pd.DataFrame, quick: bool, cores: int, sample: int | None,
                 draws: int | None, tune: int | None, chains: int | None) -> Path:
    import bambi as bmb

    if sample:                                       # testing only: fit on a random subset
        rows = rows.sample(n=min(sample, len(rows)), random_state=1).reset_index(drop=True)
    mean = rows[forecast.NUMERIC].mean()
    sd = rows[forecast.NUMERIC].std()
    fit_rows = rows.copy()
    for c in forecast.NUMERIC:
        fit_rows[f"{c}_z"] = (fit_rows[c] - mean[c]) / sd[c]

    settings = dict(draws=500, tune=500, chains=2) if quick else dict(draws=1000, tune=1000, chains=4)
    settings.update({k: v for k, v in dict(draws=draws, tune=tune, chains=chains).items() if v})
    print(f"\nFitting on {len(fit_rows):,} straights from {rows.event.nunique()} tracks "
          f"({settings['chains']} chains x {settings['draws']} draws, {cores} cores)...")

    model = bmb.Model(FORMULA, data=fit_rows, family="bernoulli", priors=deepcopy(priors()))
    start = time.perf_counter()
    try:
        idata = model.fit(target_accept=0.90, random_seed=500, cores=cores, **settings)
    except (EOFError, RuntimeError, BrokenPipeError) as e:
        if cores == 1:
            raise
        # running chains in parallel can crash on Mac + newer Python; one at a time always works
        print(f"\nParallel sampling failed ({type(e).__name__}). Re-trying one chain at a time...\n")
        model = bmb.Model(FORMULA, data=fit_rows, family="bernoulli", priors=deepcopy(priors()))
        start = time.perf_counter()
        idata = model.fit(target_accept=0.90, random_seed=500, cores=1, **settings)
    seconds = time.perf_counter() - start

    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out = folder / f"bayes_fit_latest_{stamp}.nc"
    idata.posterior.attrs["fit_seconds"] = seconds
    idata.posterior.attrs["split_key"] = f"{len(fit_rows)}-{int(fit_rows.superclip.sum())}"
    idata.to_netcdf(out)
    out.with_suffix(".scaling.json").write_text(json.dumps({
        "mean": mean.to_dict(), "sd": sd.to_dict(), "rows": len(fit_rows),
        "tracks": sorted(rows.event.unique()), "sessions": sorted(rows.session.unique()),
        "fitted": stamp, "quick": quick,
    }, indent=2))

    # quick health check, same numbers the notebook reports
    import arviz as az
    diag = az.summary(idata, kind="diagnostics")
    div = int(idata.sample_stats["diverging"].sum().item())
    print(f"\nDone in {seconds / 60:.1f} min -> {out.name}")
    print(f"Divergences: {div} | largest R-hat: {diag['r_hat'].max():.3f} (want < 1.01) | "
          f"smallest bulk ESS: {diag['ess_bulk'].min():.0f} (want > 400)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs="+", default=[datetime.now().year],
                    help="season(s) to pull races from (default: this year)")
    ap.add_argument("--weekend", help='this weekend\'s track, e.g. "Yas Marina" (adds its practice + quali)')
    ap.add_argument("--quick", action="store_true", help="2 chains x 500 draws instead of 4 x 1000")
    ap.add_argument("--no-pull", action="store_true", help="skip downloading; re-fit on saved data")
    ap.add_argument("--cores", type=int, default=1,
                    help="chains run at once (default 1, the reliable choice on Mac; "
                         "try 4 to go faster, it falls back to 1 if it crashes)")
    ap.add_argument("--draws", type=int)
    ap.add_argument("--tune", type=int)
    ap.add_argument("--chains", type=int)
    ap.add_argument("--sample", type=int, help=argparse.SUPPRESS)   # testing only
    args = ap.parse_args()

    folder = forecast.model_dir()
    if folder is None:
        raise SystemExit("Could not find the model folder (needs processed/straights_2026.parquet "
                         "and a bayes_fit_*.nc). See README.md.")
    print(f"Model folder: {folder}")

    if not args.no_pull:
        download(folder, args.years, args.weekend)
    rows = training_rows(folder, args.weekend)
    fit_and_save(folder, rows, args.quick, args.cores, args.sample,
                 args.draws, args.tune, args.chains)
    print("Refresh the dashboard and pick 'Latest update' under Model version.")


if __name__ == "__main__":       # needed so multi-core sampling works on Mac
    main()
