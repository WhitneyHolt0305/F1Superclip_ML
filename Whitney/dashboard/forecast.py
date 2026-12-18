"""Run the group's Bayesian model live, for the whole grid at any track.

How it works (no refitting, takes about a second):
  1. Load the saved fit (.nc file) — every posterior draw of the model's numbers.
  2. Build the "question list": every driver x every straight on the track x a spread of laps.
  3. Work out the chance for each row with the model's own formula, for every draw:
        chance = logistic( Intercept
                           + b_length * straight_m_z
                           + b_lap    * lap_z
                           + driver adjustment
                           + track adjustment )
  4. Average over laps, then summarise the draws: most likely chance + 90% range.

This is exactly what bambi's model.predict() does for a Bernoulli model, written out
with numpy so the dashboard does not need PyMC installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
NUMERIC = ["straight_m", "lap"]
MAX_STRAIGHT_M = 2000

# Dashboard track names <-> the model's event names (add more if they differ)
EVENT_ALIASES = {"Yas Marina": "Yas Marina Circuit"}


# -----------------------------------------------------------------------------
# Find the model files
# -----------------------------------------------------------------------------
def model_dir() -> Path | None:
    """The folder that holds the saved fits and processed/ data."""
    candidates = [HERE / "data" / "data", HERE / "data" / "model"]
    for folder in [HERE, *HERE.parents]:
        candidates.append(folder / "data")
    for c in candidates:
        if (c / "processed" / "straights_2026.parquet").exists() and list(c.glob("bayes_fit_*.nc")):
            return c
    return None


def available_fits(folder: Path) -> list[Path]:
    """Best first: fits from update_model.py (newest first), then the group's
    Abu Dhabi fit, then the earlier development fit."""
    fits = [f for f in folder.glob("bayes_fit_*.nc") if "validation" not in f.name]
    rank = lambda f: (0 if "latest" in f.name else 1 if "after_yas" in f.name else 2,
                      -f.stat().st_mtime)
    return sorted(fits, key=rank)


# -----------------------------------------------------------------------------
# Load a fit + the scaling it was trained with
# -----------------------------------------------------------------------------
def load_fit(fit_path: Path) -> dict:
    """Read the posterior draws into plain numpy arrays (small: ~4,000 draws)."""
    import xarray as xr

    post = xr.open_dataset(fit_path, group="posterior")
    flat = lambda v: post[v].values.reshape(-1, *post[v].shape[2:])   # (draws, ...)
    fit = {
        "path": fit_path,
        "intercept": flat("Intercept"),
        "b_length": flat("straight_m_z"),
        "b_lap": flat("lap_z"),
        "sd_driver": flat("1|driver_sigma"),
        "sd_event": flat("1|event_sigma"),
        "driver_fx": flat("1|driver"),
        "event_fx": flat("1|event"),
        "drivers": [str(d) for d in post["driver__factor_dim"].values],
        "events": [str(e) for e in post["event__factor_dim"].values],
        "attrs": dict(post.attrs),
    }
    post.close()
    fit["scaling"] = load_scaling(fit_path)
    return fit


def load_scaling(fit_path: Path) -> dict:
    """Means/SDs used to standardise straight_m and lap when the fit was made.

    update_model.py saves these next to each new fit. For the group's original
    fits we rebuild them from the same training rows the notebook used.
    """
    side = fit_path.with_suffix(".scaling.json")
    if side.exists():
        return json.loads(side.read_text())
    scaling = rebuild_scaling(fit_path)
    side.write_text(json.dumps(scaling, indent=2))   # cache for next time
    return scaling


def rebuild_scaling(fit_path: Path) -> dict:
    """Recreate the notebook's training rows (same split, same seeds) -> means/SDs."""
    from sklearn.model_selection import StratifiedGroupKFold

    folder = fit_path.parent
    cols = ["superclip", "straight_m", "lap", "driver", "event", "session"]
    data = clean(pd.read_parquet(folder / "processed" / "straights_2026.parquet"), cols)
    data = data[data.straight_m <= MAX_STRAIGHT_M].reset_index(drop=True)
    data["driver_session"] = data.groupby(["event", "session", "driver"], sort=False).ngroup()
    train_idx, _ = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
        data, y=data.superclip, groups=data.driver_session))
    rows = data.iloc[train_idx][cols]

    if "after_yas" in fit_path.name:
        yas = clean(pd.read_parquet(folder / "processed" / "yas_practice_quali_2026.parquet"), cols)
        rows = pd.concat([rows, yas[cols]], ignore_index=True)

    import xarray as xr
    with xr.open_dataset(fit_path, group="posterior") as post:
        saved_key = str(post.attrs.get("split_key", ""))
    # the notebooks wrote this check two ways; both start with the row count
    if saved_key and saved_key.split("-")[0] != str(len(rows)):
        key = f"{len(rows)}-{int(rows.superclip.sum())}"
        raise ValueError(f"Could not rebuild the training rows for {fit_path.name} "
                         f"(got {key}, fit says {saved_key}).")
    return {"mean": rows[NUMERIC].mean().to_dict(), "sd": rows[NUMERIC].std().to_dict(),
            "rows": len(rows)}


def clean(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df[cols].copy()
    for c in ["superclip", *NUMERIC]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    df["superclip"] = df["superclip"].astype(int)
    df["driver"] = df["driver"].astype(str)
    df["event"] = df["event"].astype(str)
    return df


# -----------------------------------------------------------------------------
# Each track's straights (the "typical" lap, same method as the notebook)
# -----------------------------------------------------------------------------
def track_straights(folder: Path) -> pd.DataFrame:
    """event, straight_num, straight_m, start_m, n, laps — one row per typical straight.

    Uses update_model.py's newest data if it exists, else the group's 2026 file.
    Race laps set the layout; a track with no race yet (e.g. a new circuit) uses
    its practice/qualifying laps instead.
    """
    proc = folder / "processed"
    latest = proc / "straights_latest.parquet"
    s = pd.read_parquet(latest if latest.exists() else proc / "straights_2026.parquet")
    if "session" not in s.columns:
        s["session"] = "Race"
    s = s[(s["straight_m"] <= MAX_STRAIGHT_M) & ~s["pit_out_lap"].fillna(False).astype(bool)]
    out = []
    for event, g in s.groupby("event"):
        race = g[g.session == "Race"]
        g = race if len(race) else g
        typ = (g.groupby("straight_num")
                 .agg(straight_m=("straight_m", "median"), start_m=("start_m", "median"),
                      n=("straight_m", "size"))
                 .reset_index())
        typ = typ[typ.n >= 0.8 * typ.n.max()]                 # straights seen on most laps
        typ["event"] = event
        typ["laps"] = int(race["lap"].max()) if len(race) else 58
        out.append(typ)
    tracks = pd.concat(out, ignore_index=True)

    # Yas Marina: the group's saved layout (matches the map labels and the Abu Dhabi demo)
    yas_path = proc / "yas_mariana_straights.parquet"
    if yas_path.exists():
        yas = pd.read_parquet(yas_path)
        yas["event"] = "Yas Marina Circuit"
        yas["laps"] = 58
        tracks = pd.concat([tracks[tracks.event != "Yas Marina Circuit"],
                            yas[["event", "straight_num", "straight_m", "start_m", "n", "laps"]]],
                           ignore_index=True)
    return tracks


# -----------------------------------------------------------------------------
# The prediction itself
# -----------------------------------------------------------------------------
def predict(fit: dict, event: str, straights: pd.DataFrame, drivers: list[str],
            laps: list[int] | None = None, seed: int = 0) -> pd.DataFrame:
    """Whole-grid forecast for one track. Returns the dashboard's predictions columns."""
    event = EVENT_ALIASES.get(event, event)
    st = straights[straights.event == event].sort_values("straight_num")
    if st.empty:
        raise ValueError(f"No straight layout for {event}.")
    if laps is None:                                   # race laps (data skips lap 1 and the last)
        laps = list(range(2, int(st.laps.iloc[0])))
    rng = np.random.default_rng(seed)
    n_draws = len(fit["intercept"])
    mean, sd = fit["scaling"]["mean"], fit["scaling"]["sd"]

    length_z = ((st.straight_m.to_numpy() - mean["straight_m"]) / sd["straight_m"])   # (S,)
    lap_z = ((np.asarray(laps, float) - mean["lap"]) / sd["lap"])                       # (L,)

    # track adjustment: known track -> its own draws; new track -> drawn from the spread
    if event in fit["events"]:
        ev = fit["event_fx"][:, fit["events"].index(event)]
        new_track = False
    else:
        ev = rng.normal(0, fit["sd_event"])
        new_track = True

    rows = []
    for drv in drivers:
        if drv in fit["drivers"]:
            dv = fit["driver_fx"][:, fit["drivers"].index(drv)]
            new_driver = False
        else:
            dv = rng.normal(0, fit["sd_driver"])
            new_driver = True
        # log-odds for every draw x straight x lap
        eta = (fit["intercept"][:, None, None] + (ev + dv)[:, None, None]
               + fit["b_length"][:, None, None] * length_z[None, :, None]
               + fit["b_lap"][:, None, None] * lap_z[None, None, :])
        p = 1 / (1 + np.exp(-eta))
        per_straight = p.mean(axis=2)                  # average over laps -> (draws, S)
        for j, (_, s) in enumerate(st.iterrows()):
            draws = per_straight[:, j]
            rows.append({
                "driver": drv, "straight_id": f"S{int(s.straight_num)}",
                "straight_length_m": round(float(s.straight_m)),
                "prob_mean": float(draws.mean()),
                "prob_low": float(np.quantile(draws, 0.05)),
                "prob_high": float(np.quantile(draws, 0.95)),
                "new_driver": new_driver, "new_track": new_track,
            })
    out = pd.DataFrame(rows)
    out.attrs["draws"] = n_draws
    return out
