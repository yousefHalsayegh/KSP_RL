"""Run six Kerbal 1 calibration flights on one dedicated KSP worker. One JSONL per flight."""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

PROFILES = ("prograde", "apoapsis", "confirmed_staging", "steering_failure", "overstage", "cruise")
ASCENTS = ("prograde", "apoapsis", "confirmed_staging")
AERO = ("static_pressure", "atmosphere_density", "mach", "angle_of_attack", "sideslip_angle", "aerodynamic_force", "drag", "lift", "speed_of_sound", "total_air_temperature")


def clamp(x, low, high):
	return min(high, max(low, x))


def clean(value):
	if isinstance(value, dict):
		return {k: clean(v) for k, v in value.items()}
	if isinstance(value, (tuple, list)):
		return [clean(x) for x in value]
	if isinstance(value, float) and not math.isfinite(value):
		return None
	return getattr(value, "name", value)


def guidance(profile, obs, elapsed, height, target):
	speed = obs["surface_speed"]
	if profile in ("prograde", "atmosphere_exit") and speed >= 10:
		return "surface_prograde", None, 1.0
	pitch, throttle = 90.0, 1.0
	if profile in ("apoapsis", "confirmed_staging"):
		pitch = clamp(90 - 75 * math.sqrt(max(0, height - 150) / 40000), 12, 90)
		throttle = clamp((target - obs["apoapsis"]) / 8000, 0.5, 1)
	elif profile == "steering_failure" and elapsed >= 3:
		pitch = -65.0
	elif profile == "cruise":
		pitch = clamp(15 + (4000 - height) / 65 - obs["vertical_speed"] * 0.55, -20, 90)
		throttle = clamp(0.65 + (150 - speed) / 180, 0.2, 1)
	return "pitch_east", pitch, throttle


def staging(profile, obs, elapsed, since_stage, empty_duration):
	stage = obs["stage"]
	if profile == "overstage":
		return stage > 2 and elapsed >= 2 and since_stage >= 1
	if since_stage < 0.5:
		return False
	if stage in (5, 4):
		delay = 2.0 if profile == "confirmed_staging" else 0.0
		return empty_duration is not None and empty_duration >= delay
	return stage == 3  # core separated, ignite upper engine; leave capsule and chute closed


def record(stream, kind, **data):
	stream.write(json.dumps(clean(dict(type=kind, **data)), allow_nan=False) + "\n")
	stream.flush()


def stage_snapshot(client, catalog):
	"""Read the controlled craft directly, independently of the stage-group telemetry."""
	start = client.sc.ut
	attached = client.vessel.parts.all
	engines = []
	for part, name, activation, decouple, engine in catalog:
		present = part in attached
		engines.append(dict(part=name, activation=activation, decouple=decouple, attached=present, thrust_N=engine.thrust if present else None))
	return dict(
		ut_start=start,
		vessel=client.vessel.name,
		root_attached=client.root_part in attached,
		stage=client.control.current_stage,
		mass_kg=client.vessel.mass,
		thrust_N=client.vessel.thrust,
		engines=engines,
		ut_end=client.sc.ut,
	)


def read_local_forces(sc, flight, frame, engine_sources, stage, vessel=None):
	"""Direct RPC reads bracketed by game UT. Force components are up, north, east."""
	forces = {"ut_start": sc.ut}
	for field in ("aerodynamic_force", "drag", "lift"):
		forces[field + "_N"] = getattr(flight, field)
	if vessel is not None:
		forces.update(
			aerodynamic_torque_Nm=getattr(flight, "aerodynamic_torque", None),
			inertial_acceleration_surface_mps2=getattr(flight, "acceleration", None),
			center_of_mass_surface_m=getattr(flight, "center_of_mass", None),
			mass_kg=vessel.mass,
			inertia_tensor_vessel_kg_m2=getattr(vessel, "inertia_tensor", None),
		)
	total = [0.0, 0.0, 0.0]
	complete = True
	readings = []
	for name, decouple, engine, nozzles in engine_sources:
		if decouple >= 0 and stage <= decouple:
			continue
		thrust = engine.thrust
		if thrust <= 0:
			continue
		directions = []
		if not nozzles:
			complete = False
		for nozzle in nozzles:
			get_direction = getattr(nozzle, "thrust_direction", None)
			direction = get_direction(frame) if get_direction is not None else None
			magnitude = getattr(nozzle, "thrust", None)
			if magnitude is None and len(nozzles) == 1:
				magnitude = thrust
			reading = {"direction": direction, "thrust_N": magnitude}
			if vessel is not None:
				get_position = getattr(nozzle, "thrust_position", None)
				reading["position_surface_m"] = get_position(frame) if get_position is not None else None
			directions.append(reading)
			if direction is None or magnitude is None:
				complete = False
			else:
				for axis in range(3):
					total[axis] += direction[axis] * magnitude
		readings.append({"part": name, "decouple_stage": decouple, "thrust_N": thrust, "nozzles": directions})
	forces.update(engine_thrust_N=total if complete else None, engines=readings, ut_end=sc.ut)
	return forces


def fly(client, args, profile, out):
	conn, sc = client.conn, client.sc
	record(out, "start", profile=profile, pad=args.save, interval_s=args.interval, limit_s=args.limit, target_apoapsis_m=args.target)
	conn.krpc.paused = False
	obs = client.load_named_save(args.save)
	v, body = client.vessel, client.vessel.orbit.body
	if obs["stage"] != 6 or obs["solid_fuel"] <= 0 or obs["liquid_fuel"] <= 0:
		raise ValueError("Expected the mixed-propellant Kerbal 1 pad save at current_stage 6.")
	parts = v.parts.all
	layout = [{"part": p.name, "activation": p.stage, "decouple": p.decouple_stage, "dry_mass": p.dry_mass} for p in parts]
	# Resources on the core that will actually be discarded (exclude upper tanks).
	core = [p.resources for p in parts if p.decouple_stage == 3 and "LiquidFuel" in p.resources.names]
	if not core:
		raise ValueError("No core LiquidFuel tanks found in decouple_stage 3.")
	engines = {stage: [] for stage in (5, 4, 2)}
	engine_catalog = []
	engine_sources = []
	for part in parts:
		engine = part.engine
		if engine is None:
			continue
		engine_sources.append((part.name, part.decouple_stage, engine, getattr(engine, "thrusters", ())))
		if args.audit_stages:
			engine_catalog.append((part, part.name, part.stage, part.decouple_stage, engine))
		# Current stage 5 tracks the boosters; 4 tracks the remaining core.
		group = {4: 5, 3: 4}.get(part.decouple_stage, 2 if part.stage == 2 else None)
		if group is not None:
			engines[group].append(engine)
	if any(not group for group in engines.values()):
		raise ValueError("Kerbal 1 booster/core/upper engine layout did not match the pad vessel.")
	burned = set()
	crossed = False
	local_flight = v.flight(client.surface_frame)
	extra = {}
	for key in AERO:
		if hasattr(type(client.flight), key):
			extra[key] = conn.add_stream(getattr, client.flight, key)
			extra[key].rate = 10
	record(
		out,
		"craft",
		vessel=v.name,
		body=body.name,
		mu=body.gravitational_parameter,
		radius=body.equatorial_radius,
		atmosphere_depth=body.atmosphere_depth,
		rotation_period=body.rotational_period,
		parts=layout,
		optional_fields=list(extra),
		vector_frame="body non-rotating: position, velocity, rotation, angular_velocity",
		local_forces_frame="vessel surface_reference_frame: up, north, east; forces in N; UT in s",
		aero_frame="body rotating",
		attitude_frame="local surface",
		resource_units="KSP units",
		resource_kg_per_unit={name: sc.Resources.density(name) for name in ("SolidFuel", "LiquidFuel", "Oxidizer", "MonoPropellant")},
	)
	atmosphere_depth = body.atmosphere_depth
	chutes = [p.parachute for p in parts if p.stage == 0 and p.parachute is not None]
	if not chutes:
		raise ValueError("Expected a stock capsule parachute in stage 0.")
	recovering = False
	quiet_since = None
	separation_request = None
	chute_opened = False
	touchdown = None
	ascent_profile = profile in ASCENTS or profile.startswith("pulse_")
	client.prepare_autopilot()
	start = sc.ut
	initial_alt = obs["altitude"]
	last_stage = start
	previous_stage = None
	empty_since = None
	manual_active = False
	airborne = False
	pending = None
	try:
		while True:
			obs = client.read_observation()
			ut = sc.ut
			elapsed = ut - start
			stage = obs["stage"]
			if args.audit_stages and separation_request is not None and ut - separation_request <= 5.0:
				for part, part_name, activation, _, engine in engine_catalog:
					if activation != 2:
						continue
					try:
						frame = client.root_part.reference_frame
						distance = math.dist(part.position(frame), client.root_part.position(frame))
						attached = part in v.parts.all
						thrust = engine.thurst
					except (RuntimeError, conn.krpc.ObjectDestroyedException) as error:
						record(out, "separation_probe", ut=ut, part=part_name, unavailable=str(error))
					else:
						record(out, "seperation_probe", ut=ut, part=part_name, attached=attached, root_distance_m=distance, engine_thrust_N=thrust)
			if obs["mass"] <= 0:
				return "spacecraft_mass_lost"
			core_fuel = sum(r.amount("LiquidFuel") for r in core) if stage >= 4 else None
			engine_state = [{"thrust": engine.thrust, "has_fuel": engine.has_fuel} for engine in engines.get(stage, ())]
			if any(e["thrust"] > 1.0 for e in engine_state):
				burned.add(stage)
			starved = stage in burned and all(not e["has_fuel"] and e["thrust"] <= 1.0 for e in engine_state)
			core_ox = sum(r.amount("Oxidizer") for r in core) if stage >= 4 else None
			if stage == 5:
				empty = obs["solid_fuel"] <= 0.01 or starved
			elif stage == 4:
				empty = min(core_fuel, core_ox) <= 0.01 or starved
			else:
				empty = False
			if empty:
				if empty_since is None or stage != previous_stage:
					empty_since = ut
			else:
				empty_since = None
			previous_stage = stage
			obs.update({key: reader() for key, reader in extra.items()})
			record(
				out,
				"sample",
				ut_read=ut,
				elapsed=elapsed,
				core_liquid_fuel=core_fuel,
				core_oxidizer=core_ox,
				tracked_engines=engine_state,
				telemetry=obs,
				local_forces=read_local_forces(sc, local_flight, client.surface_frame, engine_sources, stage),
			)
			if not crossed and obs["altitude"] >= atmosphere_depth:
				crossed = True
				record(out, "atmosphere_exit", ut=ut, altitude=obs["altitude"], stage=stage)
				print(f"{profile}: crossed atmosphere at {obs['altitude']:.0f} m", flush=True)
			if pending is not None:
				before, request_ut = pending
				if stage < before:
					record(out, "stage_observed", before=before, after=stage, observed_ut=ut, request_ut=request_ut)
					print(f"{profile}: stage {before} -> {stage} at {obs['altitude']:.0f} m", flush=True)
					if args.audit_stages:
						record(out, "stage_audit", when="observed", request_ut=request_ut, **stage_snapshot(client, engine_catalog))
					pending = None
				elif ut - request_ut > 4:
					return "stage_unconfirmed"
			situation = obs["situation"].name
			if situation not in ("pre_launch", "landed", "splashed"):
				airborne = True
			returning = profile != "steering_failure"
			grounded = airborne and situation in ("landed", "splashed")
			if grounded:
				if touchdown is None:
					touchdown = ut
				if ut - touchdown >= 5 and client.vessel_exists():
					safe = returning and stage == 0 and chute_opened and obs["surface_speed"] < 2
					return f"safe_{situation}" if safe else f"unconfirmed_recovery_{situation}"
			else:
				touchdown = None
			if elapsed >= args.limit:
				return "duration_limit"
			upper_empty = starved or min(obs["liquid_fuel"], obs["oxidizer"]) <= 0.01
			# Retain a suborbital return path. A spent capsule cannot deorbit itself.
			return_arc = ascent_profile and stage == 2 and 2 in burned and (obs["apoapsis"] >= args.target or obs["periapsis"] > 0 or obs["eccentricity"] >= 1)
			# Allow the early-staging experiment enough height to return under canopy.
			# If an ordinary flight is already descending near terrain, prioritize the pod.
			emergency = returning and airborne and not grounded and obs["vertical_speed"] < -8 and obs["surface_altitude"] < 1800
			if profile == "atmosphere_exit" and stage == 2 and crossed:
				return_arc = True
			if returning and not recovering and (emergency or stage < 2 or (stage == 2 and (upper_empty or return_arc or profile == "overstage"))):
				recovering = True
				record(
					out, "recovery_start", ut=ut, stage=stage, upper_propellant_exhausted=upper_empty, emergency_descent=emergency, periapsis=obs["periapsis"], remaining_liquid_fuel=obs["liquid_fuel"]
				)
			if recovering:
				mode, pitch, throttle = "recovery", None, 0.0
			else:
				mode, pitch, throttle = guidance("apoapsis" if profile.startswith("pulse_") else profile, obs, elapsed, obs["altitude"] - initial_alt, args.target)
			check_cutoff = profile == "atmosphere_exit" and recovering and stage == 2 and not emergency
			if check_cutoff and engine_state and sum(e["thrust"] for e in engine_state) <= 1.0:
				if quiet_since is None:
					quiet_since = ut
			else:
				quiet_since = None
			clearing_stage = separation_request is not None and ut - separation_request < 2.0
			if check_cutoff or (clearing_stage and not emergency):
				mode = "surfcase_prograde"
			inputs = [0.0, 0.0, 0.0]
			manual = profile.startswith("pulse_") and not recovering and 10 <= elapsed < 22
			if manual:
				if not manual_active:
					client.manual_control()
				for axis, onset in enumerate((10.0, 14.0, 18.0)):
					if onset <= elapsed < onset + 0.8:
						inputs[axis] = 0.2
				client.apply_controls(throttle, *inputs)
				mode, pitch = "manual_pulse", None
			elif manual_active:
				client.apply_controls(throttle, 0.0, 0.0, 0.0)
				client.ap.engaged = True
			manual_active = manual
			direction = None
			if manual:
				pass
			elif mode == "surface_prograde":
				velocity = v.velocity(body.reference_frame)
				direction = sc.transform_direction(velocity, body.reference_frame, client.surface_frame)
				client.ap.target_direction = direction
			elif recovering:
				# Keep the capsule heat shield forward during atmospheric return.
				if obs["surface_speed"] > 5 and not grounded:
					velocity = v.velocity(body.reference_frame)
					direction = sc.transform_direction(tuple(-x for x in velocity), body.reference_frame, client.surface_frame)
					client.ap.target_direction = direction
			else:
				client.ap.target_pitch_and_heading(pitch, 90)
			client.control.throttle = throttle
			fire = pending is None and (stage == 6 or staging(profile, obs, elapsed, ut - last_stage, None if empty_since is None else ut - empty_since))
			if profile == "overstage" and stage == 5 and obs["surface_altitude"] < 1200:
				fire = False
			if recovering:
				fire = pending is None and ut - last_stage >= 0.5 and stage >= 2
				if check_cutoff:
					fire = fire and quiet_since is not None and ut - quiet_since >= 1.0
				states = [c.state.name for c in chutes]
				chute_opened |= "deployed" in states
				if stage == 1 and pending is None and obs["vertical_speed"] < 0 and not grounded:
					# Older kRPC versions may lack safe_state. Use a conservative
					# stock capsule envelope there; KSP controls canopy inflation.
					within = obs["altitude"] < atmosphere_depth and obs["surface_altitude"] <= 5000
					if within:
						safe = all(c.safe_state.name == "safe" if hasattr(type(c), "safe_state") else obs["surface_speed"] < 200 and 0 < obs["dynamic_pressure"] < 12000 for c in chutes)
						fire = safe and ut - last_stage >= 0.5
				record(out, "recovery", ut=ut, stage=stage, parachutes=states, grounded=grounded)
			if fire and args.audit_stages:
				snapshot = stage_snapshot(client, engine_catalog)
			command_ut = sc.ut
			record(
				out,
				"command",
				ut=command_ut,
				mode=mode,
				pitch_deg=pitch,
				heading_deg=90 if pitch is not None else None,
				manual_inputs=inputs if manual else None,
				direction_surface=direction,
				throttle=throttle,
				stage_requested=fire,
				stage_before=stage,
			)
			if fire:
				pending = (stage, command_ut)
				last_stage = command_ut
				client.activate_next_stage()
				if args.audit_stages:
					record(out, "stage_audit", when="before", request_ut=command_ut, **snapshot)
			deadline = time.monotonic() + 15
			while sc.ut < ut + args.interval:
				if time.monotonic() >= deadline:
					raise TimeoutError("Game time stopped during collection.")
				time.sleep(0.01)
	except (RuntimeError, conn.krpc.ObjectDestroyedException):
		if client.vessel_exists():
			raise
		return "vessel_destroyed"
	finally:
		for reader in extra.values():
			try:
				reader.remove()
			except (RuntimeError, conn.krpc.ObjectDestroyedException, conn.krpc.StreamRemovedException):
				pass


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--audit-stages", action="store_true", help="Record attached engines and their actual thrust before and after each stage")
	parser.add_argument("--profile", choices=("all", "pulse_pair", "atmosphere_exit", *PROFILES), default="all")
	parser.add_argument("--save", default="kerbal1_pad")
	parser.add_argument("--rpc-port", type=int, default=50000)
	parser.add_argument("--stream-port", type=int, default=50001)
	parser.add_argument("--interval", type=float, default=0.2)
	parser.add_argument("--limit", type=float, default=2400)
	parser.add_argument("--target", type=float, default=80000, help="Suborbital return target, metres ASL; upper stage cuts off at target")
	parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "runs" / "calibration")
	args = parser.parse_args()
	if not all(math.isfinite(x) and x > 0 for x in (args.interval, args.limit, args.target)):
		parser.error("Interval, duration limit and apoapsis target must be finite and positive.")
	import krpc

	from client import KSPClient

	folder = args.out / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
	folder.mkdir(parents=True)
	profiles = PROFILES if args.profile == "all" else (args.profile,)
	if args.profile == "pulse_pair":
		profiles = ("apoapsis", "pulse_fit", "pulse_repeat")
	from flight_sim.live_tune import monitor

	for profile in profiles:
		path = folder / (profile + ".jsonl")
		print(f"{profile} -> {path}", flush=True)
		with path.open("x", encoding="utf8") as out, monitor(path, args.out):
			conn = krpc.connect(name="KSP calibration", rpc_port=args.rpc_port, stream_port=args.stream_port)
			try:
				client = KSPClient(connection=conn, recovery_save=args.save)
				reason = fly(client, args, profile, out)
				record(out, "end", outcome=reason)
				print(f"{profile}: {reason}", flush=True)
			except BaseException as exc:
				record(out, "error", exception=type(exc).__name__, detail=str(exc))
				raise
			finally:
				try:
					conn.krpc.paused = True
				finally:
					conn.close()

	import sys
	from subprocess import run

	tuner = Path(__file__).resolve().parent / "flight_sim" / "auto_calibrate.py"
	run([sys.executable, str(tuner), str(args.out)], check=True)
	run([sys.executable, str(tuner.with_name("check_ascent.py")), str(args.out)], check=True)


if __name__ == "__main__":
	main()
