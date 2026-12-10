# Data files

Put these CSVs in this folder. If a file is missing, the app shows **demo data**
for it (and a yellow banner says so).

| File | Made by | Feeds |
|---|---|---|
| `predictions.csv` | **your model notebook** | Superclipping tab (main view) |
| `model_check.csv` | **your Abu Dhabi demo code** | Model check tab |
| `track_map.csv` | `fetch_openf1.py` | Track map |
| `telemetry.csv` | `fetch_openf1.py` | Speed & throttle tab |
| `laps.csv` | `fetch_openf1.py` | Pace & tyres, speed trap |
| `weather.csv` | `fetch_openf1.py` | Conditions tab |
| `drivers.csv` | `fetch_openf1.py` | Driver names and teams |

Use the **same track name** (for example `Yas Marina`) and the **same straight
IDs** (`S1`, `S2`, ...) in every file.

---

## predictions.csv — one row per track × session × driver × straight

| Column | Example | Meaning |
|---|---|---|
| `track` | Yas Marina | Track name |
| `session` | Race | `Qualifying` or `Race` |
| `driver` | VER | 3-letter driver code |
| `straight_id` | S2 | Must match `track_map.csv` |
| `prob_mean` | 0.64 | Most likely superclip chance (posterior mean) |
| `prob_low` | 0.48 | Low end of the 90% credible interval |
| `prob_high` | 0.78 | High end of the 90% credible interval |

**How to export it from a PyMC model** (put this at the end of your model notebook):

```python
import arviz as az

# p_post = posterior draws of the predicted probability, one column per row of new_data
# (e.g. idata.posterior["p"] after pm.sample_posterior_predictive / pm.set_data)
summary = az.summary(p_post, hdi_prob=0.90)

predictions = new_data[["track", "session", "driver", "straight_id"]].copy()
predictions["prob_mean"] = summary["mean"].to_numpy()
predictions["prob_low"]  = summary["hdi_5%"].to_numpy()
predictions["prob_high"] = summary["hdi_95%"].to_numpy()
predictions.to_csv("dashboard/data/predictions.csv", index=False)
```

## model_check.csv — the Abu Dhabi before/after test

| Column | Meaning |
|---|---|
| `track` | `Yas Marina` |
| `driver` | Driver code |
| `straight_id` | `S1`, `S2`, ... |
| `prob_before` | Prediction with **no** Yas Marina data |
| `prob_after` | Prediction **after** qualifying data was added |
| `actual_rate` | Share of race laps the driver actually superclipped on that straight (0–1) |

## The other files (made by `fetch_openf1.py`)

- `track_map.csv`: `track, x, y, straight_id, distance_m` (blank `straight_id` = corner)
- `telemetry.csv`: `track, session, driver, distance_m, speed_kph, throttle_pct, superclip`
- `laps.csv`: `track, session, driver, lap_number, lap_time_s, compound, stint, speed_trap_kph`
- `weather.csv`: `track, session, minute, air_temp_c, track_temp_c, rainfall`
- `drivers.csv`: `driver, full_name, team`
