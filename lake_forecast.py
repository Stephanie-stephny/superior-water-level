"""Rolling-origin Lake Superior forecasts and audit of issued predictions."""
import argparse
import csv
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np

SOURCE = ("https://raw.githubusercontent.com/Stephanie-stephny/superior-water-level"
          "/main/Superior_Water_Level_All.csv")
HORIZONS = (1, 24, 168)
WINDOWS = {"all": None, "30d": 720, "7d": 168, "24h": 24, "1h": 1}
CAPS = (3, 10, 20)
BASELINE = "persistence"
MIN_CUTOFFS = 5
LOOKBACK_DAYS = 60


def stamp(seconds):
    return datetime.fromtimestamp(int(seconds), timezone.utc).isoformat()


def read_observations(source):
    if source.startswith(("https://", "http://")):
        with urlopen(source, timeout=45) as response:
            content = response.read().decode("utf-8-sig")
    else:
        content = Path(source).read_text(encoding="utf-8-sig")
    rows = csv.reader(io.StringIO(content))
    next(rows, None)
    observations = {}
    for line_number, row in enumerate(rows, 2):
        if not row or all(not field.strip() for field in row):
            continue
        try:
            timestamp = datetime.fromisoformat(row[0].strip())
            value = float(row[1])
            if timestamp.utcoffset() is None or timestamp.microsecond or not math.isfinite(value):
                raise ValueError("expected whole-second timestamp with timezone and finite stage")
        except (IndexError, ValueError) as exc:
            raise ValueError(f"CSV line {line_number}: {exc}") from exc
        key = int(timestamp.timestamp())
        if key in observations and observations[key] != value:
            raise ValueError(f"Conflicting readings at {stamp(key)}")
        observations[key] = value
    if len(observations) < 3:
        raise ValueError("CSV needs at least three water-level observations.")
    times = np.array(sorted(observations), dtype=np.int64)
    values = np.array([observations[t] for t in times])
    return times, values


def model_bank(times, values, step, cutoff, n_leads):
    lead = np.arange(1, n_leads + 1) * step / 3600
    bank = {BASELINE: (np.full(n_leads, values[cutoff]), 0)}
    for name, hours in WINDOWS.items():
        if hours is None:
            samples = (times[cutoff] - times[0]) // step
            grid = times[cutoff] - np.arange(samples, -1, -1) * step
            past = np.interp(grid, times[:cutoff + 1], values[:cutoff + 1])
        else:
            start = cutoff - hours * 3600 // step
            if start < 0 or times[cutoff] - times[start] != hours * 3600:
                continue
            if np.any(np.diff(times[start:cutoff + 1]) != step):
                continue
            past = values[start:cutoff + 1]
        if len(past) < 2:
            continue
        x = np.arange(1 - len(past), 1) * step / 3600
        slope, intercept = np.polyfit(x, past, 1)
        trend = slope * lead + intercept
        bank[f"trend_{name}"] = (trend, 0)
        if name == "1h":
            bank["damped_1h"] = (values[cutoff] - slope * 6 * np.expm1(-lead / 6), 0)
            continue

        residual = past - (slope * x + intercept)
        spectrum = np.abs(np.fft.rfft(residual))
        freq = np.fft.rfftfreq(len(past), d=step / 3600)
        # Search local FFT peaks at periods of 4–16 h with at least two cycles.
        bins = np.arange(1, len(freq) - 1)
        eligible = ((freq[bins] >= max(1 / 16, 2 / -x[0])) & (freq[bins] <= 1 / 4)
                    & (spectrum[bins] > spectrum[bins - 1])
                    & (spectrum[bins] >= spectrum[bins + 1]))
        peaks = bins[eligible]
        peaks = peaks[np.argsort(-spectrum[peaks], kind="stable")]
        curves = {0: trend}
        for cap in CAPS:
            count = min(cap, len(peaks), (len(past) - 2) // 2)
            if count not in curves:
                omega = 2 * np.pi * freq[peaks[:count]]
                past_angles = x[:, None] * omega
                ahead_angles = lead[:, None] * omega
                design = np.column_stack((np.ones(len(x)), np.cos(past_angles), np.sin(past_angles)))
                coefficients = np.linalg.lstsq(design, residual, rcond=None)[0]
                future = np.column_stack((np.ones(len(lead)), np.cos(ahead_angles), np.sin(ahead_angles)))
                curves[count] = trend + future @ coefficients
            bank[f"fft_{name}_k{cap}"] = (curves[count], count)
    return bank


def backtest(times, values, step, steps, live_models):
    cutoff_times = np.arange(times[-1] - LOOKBACK_DAYS * 86400, times[-1], 86400)
    origins = np.unique(np.searchsorted(times, cutoff_times))
    by_horizon = {hours: [] for hours in steps}
    for cutoff in origins:
        eligible = {}
        for hours, size in steps.items():
            target = cutoff + size
            if target < len(times) and np.all(np.diff(times[cutoff:target + 1]) == step):
                eligible[hours] = size
        if not eligible:
            continue
        bank = model_bank(times, values, step, cutoff, max(eligible.values()))
        for hours, size in eligible.items():
            actual = values[cutoff + 1:cutoff + size + 1]
            by_horizon[hours].append({
                name: float(np.mean(np.abs(curve[:size] - actual)))
                for name, (curve, _) in bank.items() if name in live_models
            })

    winners, rows = {}, []
    for hours, cases in by_horizon.items():
        # Compare models with sufficient history on the same forecast origins.
        remaining = set.intersection(*(set(case) for case in cases)) if cases else {BASELINE}
        common = cases
        # A 30-day history gap can otherwise remove that window from every ranking.
        complete = [case for case in cases if live_models.keys() <= case.keys()]
        if len(complete) >= MIN_CUTOFFS:
            common, remaining = complete, set(live_models)
        scores = {name: float(np.mean([case[name] for case in common]))
                  for name in remaining} if common else {}
        winner = BASELINE
        if len(common) >= MIN_CUTOFFS:
            best = min(scores, key=lambda name: (scores[name], name))
            if scores[best] < scores[BASELINE]:
                winner = best
        winners[hours] = winner
        for name in sorted(live_models, key=lambda key: (scores.get(key, math.inf), key)):
            rows.append({"horizon_hours": hours, "model": name,
                         "shared_cutoffs": len(common) if name in scores else 0,
                         "mae_ft": round(scores[name], 8) if name in scores else "",
                         "selected": name == winner})
    return winners, rows


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit_issued(archive, observations, latest_time, score_path, points_dir):
    rows = {}
    if score_path.exists():
        with score_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows[row["last_observation_utc"], row["horizon_hours"]] = row
    for path in sorted(archive.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        start = record["observation_epoch"]
        issued = record["issued_epoch"]
        baseline = record["persistence_ft"]
        for hours, forecast in record["forecasts"].items():
            step = record["interval_seconds"]
            prediction = np.array(forecast["stage_ft"])
            targets = start + np.arange(1, len(prediction) + 1) * step
            if targets[-1] > latest_time:
                continue
            key = (stamp(start), hours)
            future = targets > issued
            previous = rows.get(key)
            start_utc = datetime.fromtimestamp(start, timezone.utc)
            point_path = (points_dir / start_utc.strftime("%Y-%m-%d")
                          / f"{start_utc:%H%M%S}Z_{hours}h.csv")
            if (previous and int(previous["matched_points"]) == int(future.sum())
                    and (point_path.exists() or not future.any())):
                continue
            actual = np.array([observations.get(time, np.nan) for time in targets])
            matched = future & np.isfinite(actual)
            error = prediction[matched] - actual[matched]
            base_error = baseline - actual[matched]
            if previous and int(previous["matched_points"]) > int(matched.sum()):
                continue
            if future.any():
                point_path.parent.mkdir(parents=True, exist_ok=True)
                point_rows = (
                    {"origin_utc": stamp(start), "issued_utc": stamp(issued),
                     "target_utc": stamp(targets[i]), "horizon_hours": hours,
                     "lead_minutes": (i + 1) * step / 60, "model": forecast["model"],
                     "components_used": forecast["components_used"],
                     "forecast_ft": round(float(prediction[i]), 8),
                     "observed_ft": round(float(actual[i]), 8) if matched[i] else "",
                     "error_ft": round(float(prediction[i] - actual[i]), 8) if matched[i] else "",
                     "persistence_ft": baseline}
                    for i in np.flatnonzero(future)
                )
                write_csv(point_path,
                          ("origin_utc", "issued_utc", "target_utc", "horizon_hours", "lead_minutes",
                           "model", "components_used", "forecast_ft", "observed_ft", "error_ft",
                           "persistence_ft"), point_rows)
            rows[key] = {
                "issued_utc": stamp(issued), "last_observation_utc": stamp(start),
                "horizon_hours": hours, "model": forecast["model"],
                "future_points": int(future.sum()), "matched_points": int(matched.sum()),
                "mae_ft": round(float(np.mean(np.abs(error))), 8) if error.size else "",
                "rmse_ft": round(float(np.sqrt(np.mean(error**2))), 8) if error.size else "",
                "bias_ft": round(float(np.mean(error)), 8) if error.size else "",
                "endpoint_abs_error_ft": round(float(abs(prediction[-1] - actual[-1])), 8)
                if matched[-1] else "",
                "persistence_mae_ft": round(float(np.mean(np.abs(base_error))), 8)
                if error.size else "",
            }
    return [rows[key] for key in sorted(rows, key=lambda key: (key[0], int(key[1])))]


def run(source, output, issued):
    times, values = read_observations(source)
    available = int(np.searchsorted(times, issued, side="right"))
    times, values = times[:available], values[:available]
    if len(times) < 3:
        raise ValueError("Fewer than three observations are available at the issue time.")
    step = int(np.median(np.diff(times)))
    if step <= 0 or 3600 % step:
        raise ValueError(f"The median sampling interval ({step}s) must divide one hour.")
    steps = {hours: hours * 3600 // step for hours in HORIZONS}
    archive = output / "issued"
    archive.mkdir(parents=True, exist_ok=True)
    latest_time = int(times[-1])
    origin = issued - issued % 3600
    record_path = archive / f"{origin}.json"
    cutoff = int(np.searchsorted(times, origin))
    if record_path.exists():
        print(f"Already issued for {stamp(origin)}. Checking completed forecasts.")
    elif cutoff == len(times) or times[cutoff] != origin:
        print(f"Waiting for exact hourly observation {stamp(origin)}. "
              "No forecast issued for this hour on this run.")
    else:
        # Later observations can verify old forecasts, but never enter this forecast.
        history_times, history_values = times[:cutoff + 1], values[:cutoff + 1]
        bank = model_bank(history_times, history_values, step, cutoff, max(steps.values()))
        chosen, ranking = backtest(history_times, history_values, step, steps, bank)
        record = {
            "observation_epoch": origin, "issued_epoch": issued,
            "interval_seconds": step, "persistence_ft": round(float(values[cutoff]), 8),
            "forecasts": {
                str(hours): {"model": chosen[hours], "components_used": bank[chosen[hours]][1],
                             "stage_ft": bank[chosen[hours]][0][:size].round(8).tolist()}
                for hours, size in steps.items()
            },
        }
        write_csv(output / "backtest.csv",
                  ("horizon_hours", "model", "shared_cutoffs", "mae_ft", "selected"), ranking)
        live_rows = []
        for hours, forecast in record["forecasts"].items():
            for lead, prediction in enumerate(forecast["stage_ft"], 1):
                target = origin + lead * step
                if target > issued:
                    live_rows.append({"issued_utc": stamp(issued), "last_observation_utc": stamp(origin),
                                      "target_utc": stamp(target), "horizon_hours": hours,
                                      "model": forecast["model"], "components_used": forecast["components_used"],
                                      "stage_ft": prediction})
        write_csv(output / "latest.csv",
                  ("issued_utc", "last_observation_utc", "target_utc", "horizon_hours",
                   "model", "components_used", "stage_ft"), live_rows)
        record_path.write_text(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n",
                               encoding="utf-8")
        print(f"Forecast origin {stamp(origin)}. Issued {stamp(issued)}. Models: {chosen}")

    score_path = output / "live_errors.csv"
    scores = audit_issued(archive, dict(zip(times, values)), latest_time, score_path,
                          output / "verified_points")
    write_csv(score_path,
              ("issued_utc", "last_observation_utc", "horizon_hours", "model", "future_points",
               "matched_points", "mae_ft", "rmse_ft", "bias_ft", "endpoint_abs_error_ft",
               "persistence_mae_ft"), scores)
    print(f"Read {len(times)} observations. Latest: {stamp(latest_time)}. "
          f"Scored {len(scores)} completed forecast horizons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE, help="Local CSV path or public CSV URL")
    parser.add_argument("--output", type=Path, default=Path("forecast-output"))
    parser.add_argument("--issue-time", type=datetime.fromisoformat,
                        help="Optional timezone-aware issue time for testing")
    args = parser.parse_args()
    now = args.issue_time or datetime.now(timezone.utc)
    if now.utcoffset() is None:
        parser.error("--issue-time must include a UTC offset")
    run(args.source, args.output, int(now.timestamp()))
