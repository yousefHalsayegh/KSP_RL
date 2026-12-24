"""Calibrate Kerbal 1's first powered stack without running a PPO policy."""
import argparse
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .live_calibration import fit_response, flight_segments, save_steering_models
from .manual_response import body_rate, rotate
from .simulator import Attitude, KerbalSim, load_steering_models, parameters, surface, unit


# Signed pulses followed by opposite pulses keep the craft near its initial attitude.
PULSES = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 0., 0.], [0., 1., 0.],
                   [0., -1., 0.], [0., 0., 0.], [0., 0., 1.], [0., 0., -1.]])
MIXED = np.array([[1., -.6, .6], [-1., .6, -.6], [0., 0., 0.], [-.5, 1., .4],
                  [.5, -1., -.4], [0., 0., 0.], [.6, .5, -1.], [-.6, -.5, 1.]])


def command_sequence(interval, seconds, profile, round_number=0):
    """One command per fixed tick block. Holdout profiles never enter the fit."""
    holdout = profile.startswith(("check", "confirm"))
    pattern = PULSES if profile == "axes" else MIXED
    amplitude = {"straight": 0., "axes": .10, "mixed": .15, "check-a": .075, "check-b": .12,
                 "confirm-a": .11, "confirm-b": .085, "check-straight": 0., "confirm-straight": 0.}[profile]
    if not holdout:
        amplitude *= min(1. + .15 * round_number, 1.6)
    throttle_levels = {
        "straight": (1.,), "axes": (.95, .45, .8), "mixed": (.6, 1., .35),
        "check-a": (.8, .55, .95), "check-b": (.9, .4, .7),
        "confirm-a": (.83, .46, .91), "confirm-b": (.72, .96, .51),
        "check-straight": (1., .82, .98, .9), "confirm-straight": (.94, 1., .84, .97),
    }[profile]
    for i in range(int(seconds / interval)):
        elapsed = round(i * interval, 6)
        if elapsed < 2.:
            yield np.array([1., 0., 0., 0., 0.])
            continue
        shift = {"check-b": 2, "confirm-a": 3, "confirm-b": 6}.get(profile, 0)
        control = amplitude * pattern[(int((elapsed - 2.) / .6 + 1e-8) + shift) % len(pattern)]
        throttle = throttle_levels[int((elapsed - 2.) / 3.) % len(throttle_levels)]
        yield np.r_[2 * throttle - 1, control, 0.]


def read_sweep_forces(vessel, flight, frame, sources, *, stage):
    """Record the force fields required by the sweep independently of the flight logger."""
    thrust_vector = np.zeros(3)
    complete = True
    engines = []
    for name, decouple, engine, thrusters in sources:
        if decouple >= 0 and stage <= decouple:
            continue
        thrust = float(engine.thrust)
        if thrust <= 0.:
            continue
        nozzles = []
        if not thrusters:
            complete = False
        for thruster in thrusters:
            direction = thruster.thrust_direction(frame)
            magnitude = getattr(thruster, "thrust", None)
            if magnitude is None and len(thrusters) == 1:
                magnitude = thrust
            if magnitude is None:
                complete = False
            else:
                thrust_vector += np.asarray(direction) * magnitude
            nozzles.append({"direction": direction, "thrust_N": magnitude})
        engines.append({"part": name, "decouple_stage": decouple, "thrust_N": thrust, "nozzles": nozzles})
    return {
        "mass_kg": float(vessel.mass), "drag_N": flight.drag, "lift_N": flight.lift,
        "aerodynamic_force_N": flight.aerodynamic_force,
        "aerodynamic_torque_Nm": getattr(flight, "aerodynamic_torque", None),
        "inertia_tensor_vessel_kg_m2": getattr(vessel, "inertia_tensor", None),
        "engine_thrust_N": thrust_vector.tolist() if complete else None, "engines": engines,
    }


def read_state(client, body, vessel, local, inertial, flight, resources, sources, *, action):
    # Read directly while the physics tick is held. kRPC streams update after release.
    sc = client.sc
    ut = float(sc.ut)
    stage = int(vessel.control.current_stage)
    forces = read_sweep_forces(vessel, flight, local, sources, stage=stage)
    velocity = sc.transform_direction(vessel.velocity(body.reference_frame), body.reference_frame, local)
    state = {
        "ut": ut, "stage": stage, "altitude": flight.mean_altitude,
        "vertical_speed": velocity[0], "velocity_surface": velocity,
        "position": vessel.position(inertial), "velocity": vessel.velocity(inertial),
        "rotation": vessel.rotation(inertial), "angular_velocity": vessel.angular_velocity(inertial),
        "nose_surface": vessel.direction(local), "mass": forces["mass_kg"], "thrust": vessel.thrust,
        "liquid_fuel": resources.amount("LiquidFuel"), "solid_fuel": resources.amount("SolidFuel"),
        "oxidizer": resources.amount("Oxidizer"), "static_pressure": flight.static_pressure,
        "atmosphere_density": flight.atmosphere_density, "speed_of_sound": flight.speed_of_sound,
        "dynamic_pressure": flight.dynamic_pressure, "local_forces": forces,
        "action": action.tolist(),
    }
    if abs(float(sc.ut) - ut) > 1e-6:
        raise RuntimeError("KSP advanced during a held sample. Check the kRPC tick-hold timeout.")
    return state


def collect_script(client, save, expected_mass, profile, round_number, seconds, ticks):
    client.load_named_save(save)
    vessel = client.vessel
    body = vessel.orbit.body
    if body.name != "Kerbin" or vessel.control.current_stage != 6 or abs(vessel.mass - expected_mass) > 2.:
        raise ValueError("Use the calibrated Kerbal 1 Kerbin pad save at stage 6.")
    local = vessel.surface_reference_frame
    inertial = body.non_rotating_reference_frame
    flight = vessel.flight(local)
    pad_frame = surface({"position": vessel.position(inertial), "velocity": vessel.velocity(inertial)})
    resources = vessel.resources
    sources = []
    for part in vessel.parts.all:
        engine = part.engine
        if engine is not None:
            sources.append((part.name, part.decouple_stage, engine, getattr(engine, "thrusters", ())))

    krpc = client.conn.krpc
    if not all(callable(getattr(krpc, method, None)) for method in ("next_tick", "release_tick")):
        raise RuntimeError("Scripted calibration requires kRPC with next_tick and release_tick.")
    client.manual_control()
    enum = getattr(client.sc, "ControlInputMode", None)
    if enum is not None:
        vessel.control.input_mode = enum.override
    client.apply_controls(1., 0., 0., 0.)
    krpc.paused = False
    # Staging is done before the hold because it may take several physics ticks.
    client.activate_next_stage()
    initial = np.array([1., 0., 0., 0., 0.])
    rows = []
    try:
        krpc.next_tick()
        stage = vessel.control.current_stage
        if stage != 5:
            raise RuntimeError(f"Expected powered stage 5 after launch, got {stage}.")
        start = read_state(client, body, vessel, local, inertial, flight, resources, sources, action=initial)
        start["pad_surface_frame"] = pad_frame.tolist()
        rows.append(start)
        # Measure the installed game's tick duration rather than assuming 50 Hz.
        krpc.next_tick()
        tick = float(client.sc.ut - start["ut"])
        if not .005 <= tick <= .1:
            raise RuntimeError(f"Unexpected KSP physics tick duration: {tick:.6f}s.")
        first = read_state(client, body, vessel, local, inertial, flight, resources, sources, action=initial)
        first.update(dt=tick, control_ut=start["ut"])
        rows.append(first)
        interval = ticks * tick
        for action in command_sequence(interval, seconds, profile, round_number):
            before = float(client.sc.ut)
            client.apply_controls((action[0] + 1.) / 2., *action[1:4])
            try:
                for _ in range(ticks):
                    krpc.next_tick()
                if not client.vessel_exists():
                    return rows, "vessel_destroyed"
                row = read_state(client, body, vessel, local, inertial, flight, resources, sources, action=action)
            except krpc.ObjectDestroyedException:
                return rows, "vessel_destroyed"
            if row["stage"] != 5:
                return rows, "unexpected_stage_change"
            dt = row["ut"] - before
            if abs(dt - interval) > tick * .51:
                raise RuntimeError(f"Lost a physics tick during {profile}: wanted {interval:.4f}s, read {dt:.4f}s.")
            row.update(dt=dt, control_ut=before)
            rows.append(row)
            if row["solid_fuel"] <= .02:
                break
        return rows, "completed"
    finally:
        try:
            krpc.release_tick()
        finally:
            krpc.paused = True
            client.stop_controls()


def capture_round(args, folder, params, round_number, *, confirm_only=False):
    import krpc

    try:  # Accommodate Git checkouts with the historical capitalized module.
        from client import KSPClient
    except ModuleNotFoundError as error:
        if error.name != "client":
            raise
        from Client import KSPClient

    expected_mass = float(KerbalSim(1, params=params).mass[0])
    conn = krpc.connect(name="Scripted Kerbal 1 calibration", address=args.address,
                        rpc_port=args.rpc_port, stream_port=args.stream_port)
    try:
        client = KSPClient(connection=conn, recovery_save=args.save, defer_bind=True)
        fit, check = [], []
        profiles = (("confirm-a", "confirm-b", "confirm-straight") if confirm_only else
                    ("straight", "axes", "mixed", "check-a", "check-b", "check-straight"))
        for profile in profiles:
            seconds = args.seconds if profile.endswith("straight") else min(args.seconds, 20.)
            rows, end = collect_script(client, args.save, expected_mass, profile, round_number, seconds, args.ticks)
            path = folder / f"round-{round_number + 1:02d}-{profile}.jsonl"
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"[sweep] {profile}: {len(rows)} samples | {end} | {path.name}", flush=True)
            (check if profile.startswith(("check", "confirm")) else fit).append((profile, rows, end))
        return fit, check
    finally:
        conn.close()


def fit_physics(flights, prior):
    """Fit stage-5 atmosphere, thrust, fuel flow, gimbal, and three-dimensional aerodynamics."""
    rows = [row for _, flight, _ in flights for row in flight]
    physics = {}
    density = prior["density"]
    dry = dict(prior["dry"])
    dry["5"] = float(np.median([
        row["mass"] - row["solid_fuel"] * density["SolidFuel"]
        - row["liquid_fuel"] * density["LiquidFuel"] - row["oxidizer"] * density["Oxidizer"]
        for row in rows
    ]))
    physics["dry"] = dry
    # Fill sampled altitude bins with measured atmosphere. Retain the prior outside coverage.
    bins = {}
    for row in rows:
        bins.setdefault(int(row["altitude"] // 250), []).append(row)
    atmosphere = np.asarray([
        [np.median([row[name] for row in group])
         for name in ("altitude", "static_pressure", "atmosphere_density", "speed_of_sound")]
        for group in bins.values()
    ])
    atmosphere = atmosphere[np.argsort(atmosphere[:, 0])]
    old = np.asarray(prior["atmos"])
    physics["atmos"] = np.concatenate((old[old[:, 0] < atmosphere[0, 0]], atmosphere,
                                       old[old[:, 0] > atmosphere[-1, 0]])).tolist()

    engines = deepcopy(prior["engines"])
    for key, separation, fuel in (("5", 4, "solid_fuel"), ("4", 3, "liquid_fuel")):
        pressure, thrust, burn, control_time = [], [], [], []
        for _, flight, _ in flights:
            for before, after in zip(flight, flight[1:]):
                command = 1. if key == "5" else (after["action"][0] + 1.) / 2.
                actual = sum(e["thrust_N"] for e in after["local_forces"]["engines"]
                             if e["decouple_stage"] == separation)
                if actual <= 0. or command < .15 or after[fuel] < .1:
                    continue
                pressure.append(after["static_pressure"] / 101325.)
                thrust.append(actual / command)
                burn.append(before[fuel] - after[fuel])
                control_time.append((after["ut"] - before["ut"]) * command)
        if len(thrust) < 12 or np.sum(control_time) <= 0.:
            raise ValueError(f"Insufficient stage-{key} engine measurements.")
        _, slope, _ = engines[key]
        # Preserve the established pressure slope when the flight spans only a narrow pressure range.
        if np.ptp(pressure) >= .2:
            vac, slope = np.linalg.lstsq(np.column_stack((np.ones(len(pressure)), pressure)), thrust, rcond=None)[0]
        else:
            vac = np.median(np.asarray(thrust) - slope * np.asarray(pressure))
        rate = float(np.sum(burn) / np.sum(control_time))
        if not np.isfinite([vac, slope, rate]).all() or min(vac, vac + slope) <= 0 or rate <= 0:
            raise ValueError(f"Stage-{key} fit produced invalid thrust or fuel flow.")
        engines[key] = [float(vac), float(slope), rate]
    physics["engines"] = engines

    # Drag fit uses measured Mach and incidence, with bounded extrapolation at the fitted endpoints.
    aero_input, drag_target, lift_input, lift_target, gimbal_input, gimbal_target = [], [], [], [], [], []
    for _, flight, _ in flights:
        frame = np.asarray(flight[0]["pad_surface_frame"])
        for row in flight:
            q = row["dynamic_pressure"]
            velocity = np.asarray(row["velocity_surface"])
            if q > 20. and np.linalg.norm(velocity) > 5.:
                direction = unit(velocity)
                nose = np.asarray(row["nose_surface"])
                cosine = float(np.clip(nose @ direction, -1., 1.))
                normal = nose - cosine * direction
                aero_input.append((np.linalg.norm(velocity) / row["speed_of_sound"], (1. - cosine**2)))
                drag_target.append(-np.dot(row["local_forces"]["drag_N"], direction) / q)
                basis = 2. * cosine * normal
                lift_input.extend(basis)
                lift_target.extend((np.asarray(row["local_forces"]["aerodynamic_force_N"])
                                    - row["local_forces"]["drag_N"]) / q)
            nozzles = [nozzle for e in row["local_forces"]["engines"] if e["decouple_stage"] == 3
                       for nozzle in e["nozzles"] if nozzle["direction"] is not None and nozzle["thrust_N"]]
            if nozzles:
                net = np.sum([np.asarray(n["direction"]) * n["thrust_N"] for n in nozzles], axis=0)
                inverse = np.asarray(row["rotation"]) * np.array([-1., -1., -1., 1.])
                thrust_body = rotate(inverse, net @ frame)
                if thrust_body[1] > 1.:
                    gimbal_input.append([*row["action"][1:4], 1.])
                    gimbal_target.append(thrust_body[[0, 2]] / thrust_body[1])

    if len(aero_input) < 20 or len(gimbal_input) < 20:
        raise ValueError("Missing force or gimbal measurements. Use kRPC with thruster direction and thrust support.")
    mach, incidence = np.asarray(aero_input).T
    knots = np.unique(np.quantile(mach, [0., .25, .5, .75, 1.]))
    design = np.column_stack([np.interp(mach, knots, column) for column in np.eye(len(knots))] + [incidence])
    coefficients = np.linalg.lstsq(design, drag_target, rcond=None)[0]
    areas = np.maximum(coefficients[:-1], 0.)
    lift = float(np.dot(lift_input, lift_target) / max(np.dot(lift_input, lift_input), 1e-6))
    physics["stage_aero"] = {**prior.get("stage_aero", {}), "5": {
        "mach_area": np.column_stack((knots, areas)).tolist(),
        "incidence_area": max(0., float(coefficients[-1])), "lift_area": lift,
    }}
    physics["core_gimbal"] = np.linalg.lstsq(gimbal_input, gimbal_target, rcond=None)[0].tolist()
    return physics


def replay_profile(rows, model, params):
    """Drive the production physics from KSP's first powered sample and replay its fixed inputs."""
    first = rows[0]
    sim = KerbalSim(1, params=params, ground=params["pad_altitude"])
    sim.record_forces = True
    sim.stage[0] = 5
    sim.h[0] = first["altitude"]
    sim.radial[0], sim.north[0], east = first["velocity_surface"]
    sim.east[0] = east + sim.omega * (params["radius"] + sim.h[0])
    sim.solid[0] = first["solid_fuel"]
    sim.core[0] = max(first["liquid_fuel"] - params["upper"], 0.)
    frame = np.asarray(first["pad_surface_frame"]) if "pad_surface_frame" in first else surface(first)
    attitude = Attitude(1, {**model, "pad_rotation": unit(np.asarray(first["rotation"])),
                           "frame": frame, "rate_scale": 1.})
    attitude.rate[0] = body_rate(first)
    predicted = []
    for before, row in zip(rows, rows[1:]):
        dt = row["ut"] - before["ut"]
        action = np.asarray(row["action"])
        throttle = np.array([(action[0] + 1.) / 2.])
        controls = action[None, 1:4]
        substeps = max(1, int(np.ceil(dt / .1 - 1e-8)))
        interval = dt / substeps
        for _ in range(substeps):
            velocity = sim.surface_velocity()
            pressure = sim.dynamic_pressure(np.linalg.norm(velocity, axis=-1))
            attitude.advance(controls, ~sim.done, interval, velocity, pressure, throttle)
            sim.set_steering(attitude, controls)
            sim.step(throttle, sim.pitch, interval)
        if sim.done[0]:
            break
        velocity = sim.surface_velocity()[0]
        predicted.append({
            "angular_rate": attitude.rate[0].copy(),
            "nose": attitude.axes()[0][0],
            "velocity": velocity,
            "altitude": sim.h[0] - first["altitude"],
            "mass_used": first["mass"] - sim.mass[0],
            "solid_fuel_used": first["solid_fuel"] - sim.solid[0],
            "liquid_fuel_used": first["liquid_fuel"] - (sim.core[0] + sim.upper[0]),
            "dynamic_pressure": sim.dynamic_pressure(np.array([np.linalg.norm(velocity)]))[0],
            "thrust": sim.thrust_vector[0].copy(),
            "aerodynamic_force": sim.aero_vector[0].copy(),
        })
    return predicted


def score_profile(rows, predicted):
    """Return trajectory NRMSE as a fraction, with explicit near-zero signal floors."""
    if len(predicted) != len(rows) - 1 or not predicted:
        return {"coverage": len(predicted) / max(1, len(rows) - 1), "errors": {}}
    first = rows[0]
    actual = [{
        "angular_rate": body_rate(row), "nose": row["nose_surface"], "velocity": row["velocity_surface"],
        "altitude": row["altitude"] - first["altitude"], "mass_used": first["mass"] - row["mass"],
        "solid_fuel_used": first["solid_fuel"] - row["solid_fuel"],
        "liquid_fuel_used": first["liquid_fuel"] - row["liquid_fuel"],
        "dynamic_pressure": row["dynamic_pressure"],
        "thrust": row["local_forces"]["engine_thrust_N"],
        "aerodynamic_force": row["local_forces"]["aerodynamic_force_N"],
    } for row in rows[1:]]
    errors = {}
    for key, floor in (("angular_rate", .2), ("velocity", 5.), ("altitude", 10.),
                       ("mass_used", 10.), ("solid_fuel_used", 5.), ("liquid_fuel_used", 2.),
                       ("dynamic_pressure", 50.), ("thrust", 1000.), ("aerodynamic_force", 200.)):
        measured = np.asarray([row[key] for row in actual], dtype=float)
        modelled = np.asarray([row[key] for row in predicted], dtype=float)
        if measured.shape != modelled.shape or not np.isfinite(measured).all() or not np.isfinite(modelled).all():
            errors[key] = None
            continue
        if key == "angular_rate":
            # Score each pitch, roll and yaw axis separately so roll alone cannot hide a mismatch.
            denominator = np.maximum(np.sqrt(np.mean(measured**2, axis=0)), floor)
            errors[key] = float(np.max(np.sqrt(np.mean((modelled - measured)**2, axis=0)) / denominator))
        else:
            axes = tuple(range(1, measured.ndim))
            energy = np.sum(measured**2, axis=axes) if axes else measured**2
            residual = np.sum((modelled - measured)**2, axis=axes) if axes else (modelled - measured)**2
            errors[key] = float(np.sqrt(np.mean(residual)) / max(np.sqrt(np.mean(energy)), floor))
    nose = np.asarray([row["nose"] for row in actual])
    direction = np.asarray([row["nose"] for row in predicted])
    angle = np.degrees(np.arccos(np.clip((nose * direction).sum(axis=1), -1., 1.)))
    errors["nose"] = float(np.sqrt(np.mean(angle**2)) / 90.)
    return {"coverage": 1., "nose_rmse_deg": float(np.sqrt(np.mean(angle**2))), "errors": errors}


def validate_profiles(flights, params, steering, target):
    report = {}
    for profile, rows, end in flights:
        if end != "completed" or len(rows) < 20:
            report[profile] = {"passed": False, "coverage": 0., "reason": end, "errors": {}}
            continue
        result = score_profile(rows, replay_profile(rows, steering, params))
        errors = result["errors"]
        result["passed"] = bool(errors and all(value is not None and value <= target for value in errors.values()))
        report[profile] = result
    return report


def run_sweep(args, folder):
    baseline = parameters()
    steering = load_steering_models().get("5")
    fitted = []
    for round_number in range(args.rounds):
        fit, check = capture_round(args, folder, baseline, round_number)
        fitted.extend(fit)
        result = None
        for joint_fit in (False, True):
            try:
                segments = [segment for _, rows, _ in fitted for segment in flight_segments(rows)]
                model = fit_response(segments, throttle_dependent=joint_fit)
                if model is None:
                    continue
                model["control_dt"] = float(np.median([row["dt"] for _, rows, _ in fitted for row in rows[2:]]))
                physics = fit_physics(fitted, baseline)
                candidate_params = {**baseline, **physics}
                outcomes = validate_profiles(check, candidate_params, model, args.target_error)
                values = [value for item in outcomes.values() for value in item["errors"].values() if value is not None]
                complete = all(item["coverage"] == 1. and item["errors"] and
                               all(value is not None for value in item["errors"].values()) for item in outcomes.values())
                worst = max(values) if complete and values else float("inf")
                # Candidate selection uses scripted validation, not the untouched final confirmation.
                if result is None or worst < result[0]:
                    result = (worst, model, physics, outcomes)
            except (ValueError, np.linalg.LinAlgError) as error:
                print(f"[sweep] Fit skipped: {error}", flush=True)
        report = {"round": round_number + 1, "target_fraction": args.target_error, "promoted": False}
        if result is not None:
            worst, model, physics, outcomes = result
            report.update(worst_fraction=float(worst) if np.isfinite(worst) else None,
                          validation=outcomes, steering=model, physics=physics)
            if steering is not None:
                report["baseline"] = validate_profiles(check, baseline, steering, args.target_error)
            passed = all(outcome["passed"] for outcome in outcomes.values())
            if passed:
                # Collect separate confirmation flights with fixed phase/amplitude changes.
                _, confirmation = capture_round(args, folder, baseline, round_number + args.rounds, confirm_only=True)
                final = validate_profiles(confirmation, {**baseline, **physics}, model, args.target_error)
                report["confirmation"] = final
                if all(outcome["passed"] for outcome in final.values()):
                    model["calibration_id"] = hashlib.sha256(
                        json.dumps({"steering": model, "physics": physics}, sort_keys=True).encode()
                    ).hexdigest()[:12]
                    physics["physics_calibration_id"] = model["calibration_id"]
                    model["physics_calibration"] = physics
                    report["promoted"] = save_steering_models({"5": model}, physics=physics)
        else:
            report["reason"] = "fit_not_identifiable"
        (folder / f"round-{round_number + 1:02d}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        worst_fraction = report.get("worst_fraction")
        error = f"{worst_fraction:.1%}" if worst_fraction is not None else "incomplete"
        print(f"[sweep] Round {round_number + 1}/{args.rounds} | worst normalized error "
              f"{error} | promoted={bool(report['promoted'])}", flush=True)
        if report["promoted"]:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="Launch")
    parser.add_argument("--address", default="127.0.0.1")
    parser.add_argument("--rpc-port", type=int, default=50000)
    parser.add_argument("--stream-port", type=int, default=50001)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--target-error", type=float, default=.05)
    parser.add_argument("--seconds", type=float, default=38.)
    parser.add_argument("--ticks", type=int, default=10, help="KSP physics ticks per scripted control.")
    parser.add_argument("--output", type=Path, default=Path("runs/calibration/scripted"))
    args = parser.parse_args()
    if args.rounds < 1 or args.ticks < 1 or not (0 < args.target_error < 1) or not 8 <= args.seconds <= 45:
        parser.error("Use positive rounds and ticks, a target between 0 and 1, and 8 to 45 game seconds.")
    folder = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    if not run_sweep(args, folder):
        raise SystemExit(f"Calibration target not reached. Existing kerbal1.json retained. Reports: {folder}")
    print(f"Stage-5 baseline saved in flight_sim/kerbal1.json. Reports: {folder}")


if __name__ == "__main__":
    main()
