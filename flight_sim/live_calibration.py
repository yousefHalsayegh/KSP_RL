"""Fit stage-specific steering from live KSP flights and validate on held-out flights."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .manual_response import advance_rotation, body_rate, flow_torque, predict_rate, rotate


STAGES = (5, 4, 2)
NOSE = np.array([0., 1., 0.])


def read_flight(path):
    """Read flat training telemetry or the wrapped inference JSONL format."""
    rows = []
    finished = False
    wrapped = False
    with path.open(encoding="utf-8") as flight:
        for line in flight:
            event = json.loads(line)
            kind = event.get("type")
            if kind in ("initial", "transition"):
                wrapped = True
                finished |= bool(event.get("terminated") or event.get("truncated"))
                if event.get("telemetry_stale"):
                    continue
                row = {**event["telemetry"], "action": event.get("action")}
                if event.get("control_ut") is not None:
                    row["control_ut"] = event["control_ut"]
            elif kind == "end":
                finished = True
                continue
            elif kind is None and "ut" in event:
                row = event
            else:
                continue
            rows.append(row)
    # Inference writes an explicit end or terminal row. The training collector's
    # flat files have no marker, and are supplied after collection has finished.
    if not rows or (wrapped and not finished):
        return []
    return rows


def flight_segments(rows):
    """Keep each uninterrupted same-stage sequence with monotonically increasing UT."""
    if not rows:
        return []
    pad = rows[0]
    frame = np.asarray(pad["pad_surface_frame"]) if "pad_surface_frame" in pad else None
    spin = None
    if "position" in pad and "velocity" in pad:
        position = np.asarray(pad["position"], dtype=float)
        radius = np.linalg.norm(position)
        if radius > 0:
            up = position / radius
            east = np.asarray(pad["velocity"]) - np.dot(pad["velocity"], up) * up
            speed = np.linalg.norm(east)
            if speed > 0:
                east /= speed
                north = np.cross(east, up)
                if frame is None:
                    frame = np.stack((up, north, east))
                else:
                    north = frame[1]
                spin = north * (speed / radius)

    segments = []
    segment = []
    previous = None
    for row in rows:
        if previous is not None and row.get("stage") == previous.get("stage") and row["stage"] in STAGES:
            dt = float(row["ut"] - previous["ut"])
            command = np.asarray(row.get("action"), dtype=float)
            if 0 < dt < 1 and command.shape == (5,) and np.isfinite(command).all():
                # The action belongs to the interval ending at this sample.
                # Attribute the time outside the control call to the previous input.
                inputs = command[1:4]
                old = previous.get("action")
                if old is not None:
                    hold = (row["ut"] - row["control_ut"] if row.get("control_ut") is not None
                            else row.get("dt", dt))
                    new_fraction = np.clip(float(hold) / dt, 0, 1)
                    inputs = new_fraction * inputs + (1 - new_fraction) * np.asarray(old)[1:4]
                rotation = np.asarray(previous["rotation"], dtype=float)
                target = np.asarray(row["rotation"], dtype=float)
                if not (np.isfinite(rotation).all() and np.isfinite(target).all()
                        and np.linalg.norm(rotation) > 0 and np.linalg.norm(target) > 0):
                    previous = None
                    if segment:
                        segments.append(segment)
                        segment = []
                    continue
                rotation /= np.linalg.norm(rotation)
                target /= np.linalg.norm(target)
                velocity = np.zeros(3)
                pressure = 0.0
                if frame is not None and previous.get("velocity_surface") is not None:
                    velocity = np.asarray(previous["velocity_surface"]) @ frame
                    pressure = float(previous.get("dynamic_pressure") or 0.)
                elif spin is not None and "position" in previous and "velocity" in previous:
                    velocity = np.asarray(previous["velocity"]) - np.cross(spin, previous["position"])
                    pressure = float(previous.get("dynamic_pressure") or 0.)
                before, after = body_rate(previous), body_rate(row)
                if np.isfinite(np.r_[velocity, pressure, before, after]).all():
                    segment.append((row["stage"], dt, inputs, before, after,
                                    rotation, target, velocity, pressure, (command[0] + 1.) / 2.))
                    previous = row
                    continue
        if segment:
            segments.append(segment)
            segment = []
        previous = row
    if segment:
        segments.append(segment)
    return segments


def fit_response(segments, *, throttle_dependent=False):
    rows = [row for segment in segments for row in segment]
    _, dt, action, before, after, rotation, _, velocity, pressure, throttle = map(np.asarray, zip(*rows))
    controls = np.column_stack((action, np.ones(len(action))))
    if np.linalg.matrix_rank(controls) < controls.shape[1]:
        return None
    flow = flow_torque(rotation, velocity, pressure)
    gains, biases, damping, aero, throttle_gains, pressure_damping = [], [], [], [], [], []
    pressure_scale = np.clip(pressure / 10000., 0., 3.)
    for axis in range(3):
        inputs = controls
        # The roll axis is parallel to the nose, so flow alignment gives no roll torque.
        has_flow = np.std(flow[:, axis]) >= .01
        if has_flow:
            inputs = np.column_stack((controls, flow[:, axis]))
        if throttle_dependent:
            inputs = np.column_stack((inputs, action * throttle[:, None]))
        best = None
        damping_options = (0., .25, 1., 3.) if throttle_dependent else (0.,)
        for air_damping in damping_options:
            for drag in np.geomspace(.05, 12., 30):
                effective_drag = drag + air_damping * pressure_scale
                weight = -np.expm1(-effective_drag * dt) / effective_drag
                design = inputs * weight[:, None]
                target = after[:, axis] - np.exp(-effective_drag * dt) * before[:, axis]
                # Shrink the extra terms when the held controls provide weak excitation.
                penalty = np.diag(np.r_[np.zeros(4), .1 * np.linalg.norm(design[:, 4:], axis=0)])
                coef = np.linalg.lstsq(np.vstack((design, penalty)), np.r_[target, np.zeros(len(penalty))], rcond=None)[0]
                residual = design @ coef - target
                loss = float(residual @ residual + np.sum((penalty @ coef)**2))
                if best is None or loss < best[0]:
                    best = (loss, drag, air_damping, coef)
        _, drag, air_damping, coef = best
        gains.append(coef[:3])
        biases.append(coef[3])
        damping.append(drag)
        aero.append(coef[4] if has_flow else 0.)
        if throttle_dependent:
            throttle_gains.append(coef[-3:])
            pressure_damping.append(air_damping)
    model = {"gain": np.array(gains).T.tolist(), "bias": list(map(float, biases)),
             "damping": list(map(float, damping)), "aero_gain": list(map(float, aero))}
    if throttle_dependent:
        model["throttle_gain"] = np.array(throttle_gains).T.tolist()
        model["aero_rate_damping"] = pressure_damping
    return model


def score_response(segments, model, *, window_seconds=5.):
    """Score rates and attitude replay without resetting inside each window."""
    rate_errors, nose_errors = [], []
    for segment in segments:
        age = window_seconds
        for _, dt, action, before, after, rotation, target, velocity, pressure, throttle in segment:
            flow = flow_torque(rotation, velocity, pressure)
            next_rate = before if model is None else predict_rate(model, before, action, dt, flow, throttle, pressure)
            rate_errors.append(np.mean((next_rate - after)**2))

            if age >= window_seconds:
                q, rate, age = rotation, before, 0.
            substeps = int(np.ceil(dt / .1))
            for _ in range(substeps):
                flow = flow_torque(q, velocity, pressure)
                want = rate if model is None else predict_rate(model, rate, action, dt / substeps, flow, throttle, pressure)
                q = advance_rotation(q, (rate + want) * .5, dt / substeps)
                rate = want
            age += dt
            cosine = rotate(q, NOSE) @ rotate(target, NOSE)
            nose_errors.append(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
    return float(np.sqrt(np.mean(rate_errors))), float(np.sqrt(np.mean(np.square(nose_errors))))


def fit_live_flights(path, prior=None):
    from .simulator import load_steering_models

    if prior is None:
        prior = load_steering_models()
    flights = []
    for file in sorted(Path(path).glob("flight-*.jsonl")):
        if file.stem.endswith("-sim"):
            continue
        rows = read_flight(file)
        segments = flight_segments(rows)
        if segments:
            flights.append((rows, segments))

    report = {}
    for stage in STAGES:
        selected = [(rows, [segment for segment in flight if segment[0][0] == stage])
                    for rows, flight in flights]
        selected = [(rows, flight) for rows, flight in selected if flight]
        # Keep entire flights together. Two fitting flights and one held-out flight is the minimum.
        check = [segment for index, (_, flight) in enumerate(selected) if index % 5 == 0 for segment in flight]
        fit = [segment for index, (_, flight) in enumerate(selected) if index % 5 != 0 for segment in flight]
        fit_samples, check_samples = sum(map(len, fit)), sum(map(len, check))
        result = {"accepted": False, "fit_samples": fit_samples, "check_samples": check_samples,
                  "flights": len(selected)}
        report[stage] = result
        if len(selected) < 3 or fit_samples < 20 or check_samples < 10:
            result["reason"] = "insufficient_samples"
            continue
        model = fit_response(fit)
        if model is None:
            result["reason"] = "insufficient_control_variation"
            continue
        baseline = prior.get(str(stage), prior.get(stage, prior.get("5", prior.get(5))))
        baseline_rate, baseline_nose = score_response(check, baseline)
        rate, nose = score_response(check, model)
        _, baseline_sustained_nose = score_response(check, baseline, window_seconds=np.inf)
        _, sustained_nose = score_response(check, model, window_seconds=np.inf)
        intervals = [row[1] for segment in fit for row in segment]
        model["control_dt"] = float(np.clip(np.median(intervals), .1, .5))
        model["calibration_id"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:12]
        accepted = (rate < baseline_rate and nose < baseline_nose
                    and sustained_nose < baseline_sustained_nose)
        replay_checks = []
        if stage == 5 and baseline is not None:
            for rows, _ in selected[::5]:
                if rows[0].get("stage") != 6 or not all(key in rows[0] for key in
                                                         ("position", "velocity", "rotation", "mass")):
                    continue
                try:
                    previous_replay = replay_ascent(rows, baseline)
                    new_replay = replay_ascent(rows, model)
                except ValueError as error:
                    replay_checks.append({"skipped": str(error)})
                    continue
                if previous_replay["samples"] == 0 or new_replay["samples"] == 0:
                    accepted = False
                else:
                    accepted &= (new_replay["samples"] >= previous_replay["samples"] * .9
                                 and new_replay["altitude_rmse_m"] < previous_replay["altitude_rmse_m"]
                                 and new_replay["vertical_speed_rmse_mps"] < previous_replay["vertical_speed_rmse_mps"])
                replay_checks.append({"prior": previous_replay, "candidate": new_replay})
        result.update(accepted=accepted, model=model,
                      reason="improved_holdout" if accepted else "holdout_did_not_improve",
                      held_out_rmse_rad_s=rate, baseline_rmse_rad_s=baseline_rate,
                      held_out_nose_rmse_deg=nose, baseline_nose_rmse_deg=baseline_nose,
                      held_out_sustained_nose_rmse_deg=sustained_nose,
                      baseline_sustained_nose_rmse_deg=baseline_sustained_nose,
                      held_out_ascent_replays=replay_checks,
                      baseline_calibration_id=baseline.get("calibration_id", "legacy") if baseline else None,
                      calibration_id=model["calibration_id"], control_dt=model["control_dt"])
    return report


def save_steering_models(models, *, physics=None):
    """Merge calibrated stages into kerbal1.json, leaving the other stages and physics data intact."""
    from .simulator import BASE_PARAMETERS

    promoted = {str(stage): model for stage, model in models.items()
                if str(stage) in {"5", "4", "2"} and model.get("calibration_id")}
    if not promoted:
        return {}
    if physics is None and "5" in promoted:
        physics = promoted["5"].get("physics_calibration")
    for stage, model in promoted.items():
        for name, shape in (("gain", (3, 3)), ("bias", (3,)), ("damping", (3,)), ("aero_gain", (3,))):
            values = np.asarray(model.get(name), dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in the stage-{stage} steering model.")
        if (np.asarray(model["damping"]) <= 0).any():
            raise ValueError(f"Stage-{stage} steering damping must be positive.")
        dt = float(model.get("control_dt", .2))
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"Stage-{stage} control interval must be finite and positive.")

    with BASE_PARAMETERS.open(encoding="utf-8") as stream:
        parameters = json.load(stream)
    stored = parameters.setdefault("steering_models", {})
    stored.update(promoted)
    if physics is not None:
        parameters.setdefault("physics_calibration", {}).update(physics)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=BASE_PARAMETERS.parent,
                                prefix=f".{BASE_PARAMETERS.stem}-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(parameters, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(BASE_PARAMETERS)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {stage: model["calibration_id"] for stage, model in promoted.items()}


def checkpoint_models(path):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    models = (checkpoint.get("hybrid") or {}).get("models")
    if not models or not ("5" in models or 5 in models):
        raise ValueError("The checkpoint needs a stage-5 model under hybrid.models.")
    return models


def replay_ascent(rows, model, *, use_recorded_nose=False):
    """Replay one pad flight with the logged stage transitions and control timing."""
    from .simulator import Attitude, KerbalSim, parameters, surface

    pad = rows[0]
    if pad["stage"] != 6 or any(pad.get(field) is None for field in ("position", "velocity", "rotation")):
        raise ValueError("Ascent replay requires a real launchpad sample.")
    frame = surface(pad)
    params = parameters()
    physics = KerbalSim(1, params=params, ground=params["pad_altitude"])
    if abs(float(physics.mass[0]) - pad["mass"]) > 2:
        raise ValueError("Ascent replay requires the calibrated Kerbal 1 launch mass.")
    attitude = Attitude(1, {**model, "pad_rotation": pad["rotation"], "frame": frame, "rate_scale": 1.})
    previous_action = np.zeros(5)
    previous_action[0] = -1.
    peak = float(physics.h[0])
    altitude_errors, speed_errors, nose_errors = [], [], []
    for before, after in zip(rows, rows[1:]):
        action = after.get("action")
        dt = float(after["ut"] - before["ut"])
        if action is None or not 0 < dt < 1 or after["stage"] not in (5, 6):
            break
        hold = after["ut"] - after["control_ut"] if after.get("control_ut") is not None else after.get("dt", dt)
        hold = float(np.clip(hold, 0, dt))
        action = np.asarray(action)
        recorded_noses = tuple(np.asarray(row["nose_surface"]) if row.get("nose_surface") is not None
                               else rotate(np.asarray(row["rotation"]), NOSE) @ frame.T
                               for row in (before, after))
        for command, duration, stage, offset in ((previous_action, dt - hold, before["stage"], 0.),
                                                 (action, hold, after["stage"], dt - hold)):
            if duration <= 0:
                continue
            if physics.stage[0] > stage:
                physics.activate()
            substeps = int(np.ceil(duration / .1))
            sub_dt = duration / substeps
            for step in range(substeps):
                if use_recorded_nose:
                    start, end = recorded_noses
                    fraction = (offset + (step + .5) * sub_dt) / dt
                    direction = start + fraction * (end - start)
                    physics.manual_direction = (direction / np.linalg.norm(direction))[None, :]
                else:
                    velocity = physics.surface_velocity()
                    pressure = physics.dynamic_pressure(np.linalg.norm(velocity, axis=-1))
                    attitude.advance(command[None, 1:4], physics.stage < 6, sub_dt, velocity, pressure,
                                     np.array([(command[0] + 1.) / 2.]))
                    physics.set_steering(attitude, command[None, 1:4])
                physics.step(np.array([(command[0] + 1.) / 2.]), physics.pitch, sub_dt)
        previous_action = action
        if physics.done[0]:
            break
        peak = max(peak, float(physics.h[0]))
        altitude_errors.append(float(physics.h[0]) - after["altitude"])
        speed_errors.append(float(physics.radial[0]) - after["vertical_speed"])
        if not use_recorded_nose:
            observed = recorded_noses[1]
            cosine = attitude.axes()[0][0] @ observed
            nose_errors.append(float(np.degrees(np.arccos(np.clip(cosine, -1., 1.)))))
    return {"samples": len(altitude_errors), "peak_m": peak,
            "altitude_rmse_m": float(np.sqrt(np.mean(np.square(altitude_errors)))) if altitude_errors else None,
            "vertical_speed_rmse_mps": float(np.sqrt(np.mean(np.square(speed_errors)))) if speed_errors else None,
            "nose_rmse_deg": float(np.sqrt(np.mean(np.square(nose_errors)))) if nose_errors else None}


def audit_stage5_step(rows):
    """Reset each step to KSP's state and use its recorded nose to isolate translation."""
    from .simulator import KerbalSim, parameters

    params = parameters()
    sim = KerbalSim(1, params=params, ground=params["pad_altitude"])
    errors, thrust_errors = [], []
    unaligned_force_samples = 0
    for before, after in zip(rows, rows[1:]):
        if before.get("stage") != 5 or after.get("stage") != 5:
            continue
        if any(row.get(key) is None for row in (before, after)
               for key in ("velocity_surface", "nose_surface", "action")):
            continue
        dt = after["ut"] - before["ut"]
        if not 0 < dt < 1:
            continue
        hold = after["ut"] - after["control_ut"] if after.get("control_ut") is not None else after.get("dt", dt)
        hold = float(np.clip(hold, 0, dt))
        vertical, north, east = before["velocity_surface"]
        sim.h[0], sim.radial[0], sim.north[0] = before["altitude"], vertical, north
        sim.east[0] = east + sim.omega * (params["radius"] + sim.h[0])
        sim.stage[0], sim.done[0] = 5, False
        sim.solid[0] = before["solid_fuel"]
        sim.core[0] = max(before["liquid_fuel"] - params["upper"], 0)
        start, end = np.asarray(before["nose_surface"]), np.asarray(after["nose_surface"])
        for action, duration, offset in ((before["action"], dt - hold, 0.), (after["action"], hold, dt - hold)):
            if duration <= 0:
                continue
            substeps = int(np.ceil(duration / .1))
            sub_dt = duration / substeps
            for i in range(substeps):
                fraction = (offset + (i + .5) * sub_dt) / dt
                nose = start + fraction * (end - start)
                sim.manual_direction = (nose / np.linalg.norm(nose))[None, :]
                sim.step(np.array([(action[0] + 1.) / 2.]), sim.pitch, sub_dt)
        if sim.done[0]:
            continue
        errors.append(sim.surface_velocity()[0] - after["velocity_surface"])
        force_sample = after.get("local_forces") or {}
        measured_thrust = force_sample.get("engine_thrust_N")
        if measured_thrust is not None:
            offset = max(abs(force_sample[key] - after["ut"]) for key in ("ut_start", "ut_end"))
            if offset <= .05:
                thrust_errors.append(sim.thrust[0] * end - measured_thrust)
            else:
                unaligned_force_samples += 1
    result = {"samples": len(errors), "force_samples": len(thrust_errors),
              "unaligned_force_samples": unaligned_force_samples, "axes": ["up", "north", "east"]}
    if errors:
        result["next_velocity_rmse_mps"] = np.sqrt(np.mean(np.square(errors), axis=0)).tolist()
        result["next_velocity_bias_mps"] = np.mean(errors, axis=0).tolist()
    if thrust_errors:
        result["thrust_vector_rmse_N"] = np.sqrt(np.mean(np.square(thrust_errors), axis=0)).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flights", type=Path, nargs="?")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--prior", type=Path, help="JSON object of the active stage models.")
    baseline.add_argument("--checkpoint", type=Path, help="Read active stage models from a hybrid PPO checkpoint.")
    baseline.add_argument("--promote-checkpoint", type=Path,
                          help="Save the already-validated steering models from this checkpoint to kerbal1.json.")
    parser.add_argument("--save-base", action="store_true", help="Save stages that pass this fit to kerbal1.json.")
    parser.add_argument("--replay", type=Path, help="Replay one real stage-5 pad flight with and without recorded nose.")
    args = parser.parse_args()
    if args.promote_checkpoint:
        if args.flights or args.replay or args.save_base:
            parser.error("--promote-checkpoint takes only the checkpoint path.")
        try:
            saved = save_steering_models(checkpoint_models(args.promote_checkpoint))
        except ValueError as error:
            parser.error(str(error))
        if not saved:
            parser.error("The checkpoint has no stage models with a calibration ID.")
        print(json.dumps({"saved_to_kerbal1_json": saved}, indent=2))
        return
    if args.flights is None:
        parser.error("Provide the flight directory or --promote-checkpoint.")
    prior = json.loads(args.prior.read_text(encoding="utf-8")) if args.prior else None
    if args.checkpoint:
        try:
            prior = checkpoint_models(args.checkpoint)
        except ValueError as error:
            parser.error(str(error))
    report = fit_live_flights(args.flights, prior)
    if args.replay is not None:
        model = report[5].get("model")
        if model is None:
            parser.error("Replay requires a fitted stage-5 model.")
        rows = read_flight(args.replay)
        if not rows:
            parser.error("Replay requires a complete flight.")
        report["replay"] = {"flight": str(args.replay),
                            "candidate": replay_ascent(rows, model),
                            "recorded_nose": replay_ascent(rows, model, use_recorded_nose=True),
                            "stage5_single_step": audit_stage5_step(rows)}
        if prior and ("5" in prior or 5 in prior):
            report["replay"]["prior"] = replay_ascent(rows, prior.get("5", prior.get(5)))
    if args.save_base:
        accepted = {stage: report[stage]["model"] for stage in STAGES if report[stage]["accepted"]}
        report["saved_to_kerbal1_json"] = save_steering_models(accepted)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
