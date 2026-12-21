"""Fit manual steering response from completed live PPO flights."""
import json
from pathlib import Path

import numpy as np

from .manual_response import body_rate, predict_rate


def fit_live_flights(path, prior=None):
    prior = prior or {}
    # Split by flight. Adjacent telemetry samples from one flight are correlated.
    groups = {stage: [[], []] for stage in (5, 4, 2)}
    for index, flight_path in enumerate(sorted(Path(path).glob("flight-*.jsonl"))):
        previous = None
        with flight_path.open(encoding="utf-8") as flight:
            for line in flight:
                row = json.loads(line)
                dt = row["dt"]
                if (previous and row["stage"] == previous["stage"] and row["stage"] in groups
                        and 0 < dt < 1 and 0 < row["ut"] - previous["ut"] < 1):
                    groups[row["stage"]][int(index % 5 == 0)].append(
                        (dt, row["action"][1:4], body_rate(previous), body_rate(row))
                    )
                previous = row

    report = {}
    for stage, (fit, check) in groups.items():
        if len(fit) < 20 or len(check) < 10:
            report[stage] = {"accepted": False, "reason": "insufficient_samples",
                             "fit_samples": len(fit), "check_samples": len(check)}
            continue

        def arrays(rows):
            dt, action, before, after = map(np.asarray, zip(*rows))
            return dt[:, None], action, before, after

        dt, action, before, after = arrays(fit)
        if np.linalg.matrix_rank(np.column_stack((action, np.ones(len(action))))) != 4:
            report[stage] = {"accepted": False, "reason": "insufficient_control_variation"}
            continue
        best = None
        # Select damping using fitting flights only.
        for damping in np.geomspace(0.05, 12, 30):
            decay = np.exp(-damping * dt)
            weights = -np.expm1(-damping * dt) / damping
            inputs = np.column_stack((action, np.ones(len(action)))) * weights
            targets = after - decay * before
            coefficients = np.linalg.lstsq(inputs, targets, rcond=None)[0]
            error = float(np.mean((inputs @ coefficients - targets)**2))
            if best is None or error < best[0]:
                best = (error, damping, coefficients)
        _, damping, coefficients = best
        model = {"damping": [float(damping)] * 3,
                 "gain": coefficients[:3].tolist(), "bias": coefficients[3].tolist()}
        dt, action, before, after = arrays(check)
        previous = prior.get(str(stage))
        reference = before if previous is None else predict_rate(previous, before, action, dt)
        baseline = float(np.sqrt(np.mean((after - reference)**2)))
        error = float(np.sqrt(np.mean((after - predict_rate(model, before, action, dt))**2)))
        report[stage] = {"accepted": error < baseline, "model": model,
                         "held_out_rmse_rad_s": error, "baseline_rmse_rad_s": baseline,
                         "fit_samples": len(fit), "check_samples": len(check)}
    return report
