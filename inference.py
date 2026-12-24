"""Record trained KSP policies and compare frozen policies against the simulator."""

import ctypes
import inspect
import json
import math
import shutil
import subprocess
import time
from contextlib import contextmanager, nullcontext
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from agent import PPOAgent
from client import KSPClient
from environment import KSPEnvironment

MILESTONES = (5000, 20000, 40000, 70000)


def add_inference_args(parser):
	parser.add_argument("--inference-runs", type=int, default=0, help="Run this many recorded pad flights in one live KSP instance.")
	parser.add_argument("--inference-output", type=Path, default=Path("runs/inference"))
	parser.add_argument("--inference-save", default="Launch", help="Named pad save in the current KSP game.")
	parser.add_argument("--inference-max-steps", type=int, default=3000)
	parser.add_argument("--inference-recorder", choices=("ffmpeg", "nvidia", "none"), default="ffmpeg", help="Capture the KSP window with FFmpeg, or record manually with NVIDIA App.")
	parser.add_argument("--inference-fps", type=int, default=30)
	parser.add_argument("--inference-capture", choices=("gdigrab", "gfxcapture", "window-region"), default="gdigrab", help="FFmpeg window capture backend, including a cropped visible window region.")
	parser.add_argument("--inference-hwnd", type=lambda value: int(value, 0), help="KSP window handle, required for recording with --reuse-games.")
	parser.add_argument("--inference-sampled", action="store_true", help="Sample from the policy as during training.")
	parser.add_argument("--inference-compare-sim", action="store_true", help="Compare each KSP flight with the same frozen policy in the hybrid simulator.")


def json_value(value):
	if isinstance(value, np.ndarray):
		return json_value(value.tolist())
	if isinstance(value, np.generic):
		return json_value(value.item())
	if isinstance(value, float) and not math.isfinite(value):
		return None
	if isinstance(value, dict):
		return {key: json_value(item) for key, item in value.items()}
	if isinstance(value, (tuple, list)):
		return [json_value(item) for item in value]
	return getattr(value, "name", value)


def record(stream, kind, **data):
	stream.write(json.dumps(json_value(dict(type=kind, **data)), allow_nan=False) + "\n")
	stream.flush()


def flight_vectors(nose, velocity):
	"""Both inputs use the local up, north, east axes."""
	nose = np.array(nose, dtype=float, copy=True)
	velocity = np.asarray(velocity, dtype=float)
	nose_length = np.linalg.norm(nose)
	if not np.isfinite(nose_length) or nose_length <= 0 or not np.isfinite(velocity).all():
		return {}
	nose /= nose_length
	speed = np.linalg.norm(velocity)
	return {"nose_surface": nose.tolist(), "velocity_surface": velocity.tolist(), "nose_to_prograde": float(np.clip(nose @ velocity / speed, -1, 1)) if speed >= 0.5 else None}


def ksp_flight_vectors(client):
	vessel = client.vessel
	local = vessel.surface_reference_frame
	body = vessel.orbit.body.reference_frame
	velocity = client.sc.transform_direction(vessel.velocity(body), body, local)
	return flight_vectors(vessel.direction(local), velocity)


def sim_flight_vectors(simulation):
	physics = simulation.sim
	nose = simulation.attitude.axes()[0][0]
	east = physics.east[0] - physics.omega * (physics.p["radius"] + physics.h[0])
	return flight_vectors(nose, (physics.radial[0], physics.north[0], east))


def compare_flight_samples(ksp, sim, goal_m, tolerance=0.25):
	"""Match nearest samples in elapsed game time, then compare same-stage dynamics."""
	result = {"ksp_peak_m": max(row["altitude"] for row in ksp), "sim_peak_m": max(row["altitude"] for row in sim)}
	result["peak_bias_m"] = result["sim_peak_m"] - result["ksp_peak_m"]
	for name in ("ksp", "sim"):
		result[f"{name}_reached"] = int(result[f"{name}_peak_m"] >= goal_m)
	result["reach_gap"] = result["sim_reached"] - result["ksp_reached"]
	ksp_times = np.array([row["elapsed"] for row in ksp])
	sim_times = np.array([row["elapsed"] for row in sim])
	right = np.searchsorted(sim_times, ksp_times).clip(0, len(sim_times) - 1)
	left = np.maximum(0, right - 1)
	nearest = np.where(abs(ksp_times - sim_times[left]) <= abs(ksp_times - sim_times[right]), left, right)
	matched = [(row, sim[i]) for row, i in zip(ksp, nearest) if abs(row["elapsed"] - sim_times[i]) <= tolerance]
	same_stage = [(live, model) for live, model in matched if live.get("stage") is not None and live["stage"] == model.get("stage")]
	result["time_match_fraction"] = len(matched) / len(ksp)
	result["stage_agreement"] = len(same_stage) / len(matched) if matched else None
	result["same_stage_samples"] = len(same_stage)
	for field in ("altitude", "vertical_speed", "horizontal_speed", "mass", "thrust", "apoapsis", "periapsis"):
		errors = [abs(live[field] - model[field]) for live, model in same_stage if live.get(field) is not None and model.get(field) is not None]
		result[f"{field}_mae"] = float(np.mean(errors)) if errors else None
	controls = [(live["action"], model["action"]) for live, model in same_stage if "action" in live and "action" in model]
	if controls:
		for index, name in enumerate(("throttle_command", "pitch_command", "yaw_command", "roll_command")):
			result[f"{name}_mae"] = float(np.mean([abs(a[index] - b[index]) for a, b in controls]))
	vector_matches = [(live, model) for live, model in same_stage if "nose_surface" in live and "nose_surface" in model]
	result["vector_samples"] = len(vector_matches)
	if vector_matches:
		result["nose_angle_error_deg"] = float(np.mean([math.degrees(math.acos(np.clip(np.dot(live["nose_surface"], model["nose_surface"]), -1, 1))) for live, model in vector_matches]))
		result["surface_velocity_error_mps"] = float(np.mean([np.linalg.norm(np.subtract(live["velocity_surface"], model["velocity_surface"])) for live, model in vector_matches]))
	return result


def read_flight_samples(path):
	rows = []
	with path.open(encoding="utf-8") as stream:
		for line in stream:
			event = json.loads(line)
			if event["type"] in ("initial", "transition") and not event.get("telemetry_stale"):
				row = event["telemetry"]
				if row.get("elapsed") is not None and row.get("altitude") is not None:
					if event.get("action") is not None:
						row["action"] = event["action"]
					rows.append(row)
	return rows


@contextmanager
def frozen_policy_seed(agent, seed):
	device = torch.device(agent.device)
	devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
	with torch.random.fork_rng(devices=devices):
		torch.random.default_generator.manual_seed(seed)
		if devices:
			torch.cuda.default_generators[devices[0]].manual_seed(seed)
		yield


def record_sim_flight(agent, simulation, args, path, seed):
	observation_names = simulation.envs[0].observation_names
	elapsed = 0.0
	with path.open("x", encoding="utf-8") as stream, frozen_policy_seed(agent, seed):
		state = simulation.states[0]
		record(stream, "start", seed=seed, observation_names=list(observation_names))
		record(stream, "initial", telemetry={"altitude": float(simulation.sim.h[0]), "stage": int(simulation.sim.stage[0]), "elapsed": 0.0, **sim_flight_vectors(simulation)})
		for step in range(1, args.inference_max_steps + 1):
			action = agent.act(state, deterministic=not args.inference_sampled)["action"]
			states, rewards, terminated, truncated, infos = simulation.step(np.asarray(action)[None, :])
			info = infos[0]
			stale = info.get("telemetry_stale", False)
			row = dict(info.get("telemetry", {}))
			if not stale:
				dt = float(row["dt"])
				if not math.isfinite(dt) or dt <= 0:
					raise ValueError(f"Invalid simulator timestep at inference step {step}: {dt}.")
				elapsed += dt
			row["elapsed"] = elapsed
			done = bool(terminated[0] or truncated[0])
			# SharedSim can reset the physics arrays before returning a terminal transition.
			if not (done or stale):
				row.update(sim_flight_vectors(simulation))
			record(
				stream,
				"transition",
				step=step,
				action=action,
				reward=rewards[0],
				reward_components=info.get("reward_components", {}),
				telemetry=row,
				telemetry_stale=stale,
				reason=info.get("end_reason"),
				terminated=terminated[0],
				truncated=truncated[0],
			)
			if done:
				break
			state = states[0]


def evaluate_frozen_policy(agent, env, client, args, folder, checkpoint_path, make_sim, *, ffmpeg=None, window_handle=None, on_pair=None):
	"""Report each completed pair and return the aggregate for the training log."""
	folder.mkdir(parents=True, exist_ok=True)
	goal = env.ascent_goal
	pairs = []
	was_training = agent.training
	agent.eval()
	try:
		for number in range(1, args.inference_runs + 1):
			seed = args.seed + number - 1
			pad = client.load_named_save(args.inference_save)
			client.conn.krpc.paused = True
			sim = make_sim(pad)
			if tuple(sim.envs[0].observation_names) != tuple(env.observation_names):
				raise ValueError("Frozen comparison requires identical observation names and order.")
			sim_path = folder / f"flight-{number:03d}-sim.jsonl"
			ksp_path = folder / f"flight-{number:03d}.jsonl"
			record_sim_flight(agent, sim, args, sim_path, seed)
			with frozen_policy_seed(agent, seed):
				record_flight(agent, env, client, args, ksp_path, number, checkpoint_path, ffmpeg, window_handle, pad=pad, comparison_seed=seed)
			pair = compare_flight_samples(read_flight_samples(ksp_path), read_flight_samples(sim_path), goal)
			pairs.append(pair)
			print(f"Pair {number} | KSP {pair['ksp_peak_m']:.0f} m | sim {pair['sim_peak_m']:.0f} m | sim minus KSP {pair['peak_bias_m']:+.0f} m", flush=True)
			(folder / "comparison.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
			if on_pair is not None:
				on_pair(number, pair)
	finally:
		agent.train(was_training)
		try:
			client.stop_controls()
		finally:
			client.conn.krpc.paused = True
	metrics = {"sim_ksp/goal_m": goal, "sim_ksp/pairs": len(pairs)}
	for key in dict.fromkeys(key for pair in pairs for key in pair):
		values = [pair[key] for pair in pairs if pair.get(key) is not None]
		if values:
			metrics[f"sim_ksp/{key}"] = float(np.mean(values))
	return metrics


def capture_window_owner(hwnd):
	user32 = ctypes.WinDLL("user32", use_last_error=True)
	get_owner = user32.GetWindowThreadProcessId
	get_owner.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
	get_owner.restype = wintypes.DWORD
	owner = wintypes.DWORD()
	if not get_owner(hwnd, ctypes.byref(owner)):
		raise ValueError(f"{hwnd} is not a valid Windows window handle. For a newly launched KSP worker, omit --inference-hwnd and pass find_window from main.py.")
	return owner.value


def reported_frames(lines):
	counts = (line[6:].strip() for line in lines if line.startswith("frame="))
	return max((int(count) for count in counts if count.isdigit()), default=0)


def visible_window_bounds(hwnd):
	dwmapi = ctypes.WinDLL("dwmapi")
	get_bounds = dwmapi.DwmGetWindowAttribute
	get_bounds.argtypes = (wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
	get_bounds.restype = ctypes.c_long
	bounds = wintypes.RECT()
	extended_frame_bounds = 9
	result = get_bounds(hwnd, extended_frame_bounds, ctypes.byref(bounds), ctypes.sizeof(bounds))
	width, height = bounds.right - bounds.left, bounds.bottom - bounds.top
	if result != 0 or width <= 0 or height <= 0:
		raise RuntimeError(f"Could not get visible bounds for KSP window {hwnd}.")
	return bounds.left, bounds.top, width, height


def capture_args(backend, hwnd, fps):
	pad = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
	if backend == "gfxcapture":
		source = f"gfxcapture=hwnd={hwnd}:max_framerate={fps}:capture_cursor=0"
		return ["-filter_complex", f"{source},hwdownload,format=bgra,{pad}"]
	input_options = ["-f", "gdigrab", "-framerate", str(fps), "-draw_mouse", "0"]
	if backend == "window-region":
		left, top, width, height = visible_window_bounds(hwnd)
		return [*input_options, "-offset_x", str(left), "-offset_y", str(top), "-video_size", f"{width}x{height}", "-i", "desktop", "-vf", pad]
	return [*input_options, "-i", f"hwnd={hwnd}", "-vf", pad]


@contextmanager
def capture_video(ffmpeg, hwnd, fps, path, backend="gdigrab"):
	temporary = path.with_suffix(".partial.mp4")
	log_path = path.with_suffix(".ffmpeg.log")
	with log_path.open("xb") as log:
		process = subprocess.Popen(
			[
				ffmpeg,
				"-hide_banner",
				"-loglevel",
				"warning",
				"-n",
				"-nostats",
				"-stats_period",
				"0.2",
				"-progress",
				"pipe:1",
				*capture_args(backend, hwnd, fps),
				"-an",
				"-c:v",
				"libx264",
				"-preset",
				"ultrafast",
				"-tune",
				"zerolatency",
				"-crf",
				"22",
				"-pix_fmt",
				"yuv420p",
				"-flush_packets",
				"1",
				"-movflags",
				"+faststart",
				str(temporary),
			],
			stdin=subprocess.PIPE,
			stdout=log,
			stderr=log,
		)
		try:
			deadline = time.monotonic() + 10
			while True:
				lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
				exit_code = process.poll()
				if exit_code is not None or time.monotonic() >= deadline:
					reason = f"exit code {exit_code}" if exit_code is not None else "no video frame in 10 seconds"
					details = "\n".join(lines[-16:]) or "FFmpeg produced no diagnostic output."
					raise RuntimeError(f"FFmpeg could not capture KSP window {hwnd} ({reason}). Log: {log_path}\n{details}")
				if reported_frames(lines) > 0:
					break
				time.sleep(0.05)
			yield process
		finally:
			try:
				if process.poll() is None:
					try:
						process.stdin.write(b"q\n")
						process.stdin.flush()
					except BrokenPipeError:
						pass
				process.wait(timeout=10)
			except subprocess.TimeoutExpired:
				process.kill()
				process.wait()
			finally:
				process.stdin.close()
			if process.returncode == 0 and temporary.is_file() and temporary.stat().st_size > 0:
				temporary.replace(path)


def record_flight(agent, env, client, args, path, number, checkpoint_path, ffmpeg, window_handle, pad=None, comparison_seed=None):
	paired = comparison_seed is not None
	with path.open("x", encoding="utf-8") as stream:
		record(
			stream,
			"start",
			flight=number,
			checkpoint=str(checkpoint_path),
			save=args.inference_save,
			deterministic=not args.inference_sampled,
			seed=comparison_seed,
			goal_m=getattr(env, "ascent_goal", None),
			observation_names=list(env.observation_names),
		)
		try:
			observation = client.load_named_save(args.inference_save) if pad is None else pad
			state = env.reset_from_observation(observation)
			client.manual_control()
			video = path.with_suffix(".mp4")
			capture = capture_video(ffmpeg, window_handle(), args.inference_fps, video, args.inference_capture) if ffmpeg is not None else nullcontext()
			with capture as recorder:
				started_utc = datetime.now(timezone.utc).isoformat()
				last_frame_at = time.monotonic()
				next_frame_check = last_frame_at + 1.0
				last_frame_count = 0
				capture_log = video.with_suffix(".ffmpeg.log")
				observation = dict(observation)
				if paired:
					observation.update(ksp_flight_vectors(client))
					observation["elapsed"] = 0.0
					start_ut = float(client.sc.ut)
				client.resume_collection()
				peak = float(observation["altitude"])
				initial_stage = observation.get("stage")
				final_stage = initial_stage
				highest_stage_signal = -1.0
				total_reward = 0.0
				record(stream, "initial", telemetry=observation)
				for step in range(1, args.inference_max_steps + 1):
					if recorder is not None:
						if recorder.poll() is not None:
							raise RuntimeError(f"KSP video capture stopped. See {capture_log}.")
						now = time.monotonic()
						if now >= next_frame_check:
							frame_count = reported_frames(capture_log.read_text(encoding="utf-8", errors="replace").splitlines())
							if frame_count > last_frame_count:
								last_frame_count = frame_count
								last_frame_at = now
							elif now - last_frame_at >= 5.0:
								raise RuntimeError(f"FFmpeg frame count stayed at {frame_count} for 5 seconds. See {capture_log}.")
							next_frame_check = now + 1.0
					decision = agent.act(state, deterministic=not args.inference_sampled)
					action = decision["action"]
					throttle = float((action[0] + 1) / 2)
					stage_signal = float(action[4])
					highest_stage_signal = max(highest_stage_signal, stage_signal)
					if step == 1:
						mode = "sampled" if args.inference_sampled else "deterministic"
						print(
							f"Flight {number} PPO ({mode}): throttle={throttle:.3f}, pitch={action[1]:+.3f}, yaw={action[2]:+.3f}, roll={action[3]:+.3f}, stage_signal={stage_signal:+.3f}", flush=True
						)
					record(stream, "action", step=step, throttle=throttle, pitch=float(action[1]), yaw=float(action[2]), roll=float(action[3]), stage_signal=stage_signal)
					state, reward, terminated, truncated, info = env.step(action)
					telemetry = dict(info.get("telemetry", {}))
					if not info.get("telemetry_stale", False):
						if paired and "ut" in telemetry:
							telemetry["elapsed"] = max(0.0, float(telemetry["ut"]) - start_ut)
							if not (terminated or truncated):
								telemetry.update(ksp_flight_vectors(client))
						if "altitude" in telemetry:
							peak = max(peak, float(telemetry["altitude"]))
						stage = telemetry.get("stage", final_stage)
						if step == 1 or stage != final_stage:
							print(f"Flight {number} KSP step {step}: stage={stage}, dt={telemetry.get('dt')}, thrust={telemetry.get('thrust')} N", flush=True)
						final_stage = stage
					total_reward += float(reward)
					limited = step == args.inference_max_steps and not (terminated or truncated)
					reason = "inference_step_limit" if limited else info.get("end_reason") or ("truncated" if truncated else None)
					record(
						stream,
						"transition",
						step=step,
						reward=reward,
						action=action,
						reward_components=info.get("reward_components", {}),
						telemetry=telemetry,
						telemetry_stale=info.get("telemetry_stale", False),
						terminated=terminated,
						truncated=truncated or limited,
						reason=reason,
					)
					if terminated or truncated or limited:
						summary = dict(
							flight=number,
							steps=step,
							peak_altitude_m=peak,
							episode_return=total_reward,
							reason=reason,
							success=bool(info.get("success", False)),
							initial_stage=initial_stage,
							final_stage=final_stage,
							max_stage_signal=highest_stage_signal,
						)
						if initial_stage is not None and final_stage == initial_stage:
							print(f"Flight {number}: KSP stayed in stage {initial_stage}; maximum PPO stage signal={highest_stage_signal:+.3f}", flush=True)
						client.stop_controls()
						client.conn.krpc.paused = True
						break
			summary.update(recording_backend=args.inference_recorder, started_utc=started_utc, ended_utc=datetime.now(timezone.utc).isoformat())
			if ffmpeg is not None:
				if not video.is_file():
					raise RuntimeError(f"FFmpeg did not finalize {video}. See {video.with_suffix('.ffmpeg.log')}.")
				summary["video"] = video.name
				summary["video_frames"] = reported_frames(video.with_suffix(".ffmpeg.log").read_text(encoding="utf-8", errors="replace").splitlines())
				print(f"Flight {number} capture: {summary['video_frames']} encoded frames ({args.inference_capture})", flush=True)
			record(stream, "end", **summary)
			return summary
		except (Exception, KeyboardInterrupt) as error:
			record(stream, "error", exception=type(error).__name__, detail=str(error))
			raise


def run_inference(args, worker, *, find_window=None, make_sim=None, on_pair=None):
	if args.headless and args.inference_recorder != "none":
		raise ValueError("Video capture requires a visible KSP window. Omit --headless.")
	if args.inference_fps <= 0:
		raise ValueError("--inference-fps must be positive.")
	ffmpeg = None
	if args.inference_recorder == "ffmpeg":
		ffmpeg = shutil.which("ffmpeg")
		if ffmpeg is None:
			raise FileNotFoundError("Install FFmpeg, or use --inference-recorder nvidia.")
		if args.inference_capture == "gfxcapture":
			filters = subprocess.check_output([ffmpeg, "-hide_banner", "-filters"], text=True)
			if not any("gfxcapture" in row.split() for row in filters.splitlines()):
				raise RuntimeError("This FFmpeg build does not include the gfxcapture filter.")
	process = worker.get("process")

	def window_handle():
		hwnd = args.inference_hwnd
		if hwnd is None:
			if process is None:
				raise ValueError("With --reuse-games, provide the live KSP MainWindowHandle using --inference-hwnd.")
			if find_window is None:
				raise ValueError("Call run_inference(args, workers[0], find_window=find_window) from main.py.")
			hwnd = find_window(process.pid)
			if not hwnd:
				raise RuntimeError(f"No visible KSP window found for process {process.pid}.")
		if hwnd <= 0:
			raise ValueError("--inference-hwnd must be a positive Windows window handle.")
		owner = capture_window_owner(hwnd)
		if process is not None and owner != process.pid:
			raise ValueError(f"Window handle {hwnd} belongs to PID {owner}, expected KSP PID {process.pid}.")
		return hwnd

	if ffmpeg is not None:
		hwnd = window_handle()
		print(f"FFmpeg capture target: hwnd={hwnd} (0x{hwnd:X})", flush=True)
	checkpoint_path = Path("models") / args.checkpoint
	checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
	hybrid = checkpoint.get("hybrid")
	if checkpoint.get("contract") == "ascent_manual_v1":
		raise ValueError("Choose a live PPO or hybrid PPO checkpoint with the live environment schema.")
	names = checkpoint.get("observation_names")
	if not names or checkpoint.get("action_size", 5) != 5:
		raise ValueError("Inference requires a checkpoint with observation names and five actions.")

	config = checkpoint.get("config", {})
	saved_environment = config.get("environment") or {}
	parameters = inspect.signature(KSPEnvironment).parameters
	options = {key: value for key, value in saved_environment.items() if key in parameters}
	options.setdefault("task", "orbit")
	options.setdefault("episode_seconds", config.get("episode_seconds", args.episode_seconds))
	if hybrid is not None:
		if "shared_ascent" not in parameters:
			raise ValueError("Install the hybrid KSPEnvironment before opening this hybrid checkpoint.")
		options["shared_ascent"] = True

	# The worker's connection is owned by main.py.
	connection = worker["connection"]
	connection.krpc.paused = False
	client = KSPClient(connection=connection, recovery_save=args.inference_save)
	try:
		pad = client.load_named_save(args.inference_save)
		connection.krpc.paused = True
		env = KSPEnvironment(client, **options)
		for name in ("stationary_timeout", "stationary_speed"):
			if name in saved_environment:
				setattr(env, name, float(saved_environment[name]))
		if hybrid is not None:
			level = int(hybrid["level"])
			if not 0 <= level <= len(MILESTONES):
				raise ValueError(f"Invalid hybrid milestone index: {level}.")
			env.ascent_goal = MILESTONES[min(level, len(MILESTONES) - 1)]
		if tuple(names) != tuple(env.observation_names):
			raise ValueError("Checkpoint observation names or order differ from this KSP environment.")

		model = checkpoint["model"]
		agent = PPOAgent(observation_size=len(names), action_size=5, hidden_size=model["actor.0.weight"].shape[0], device=args.device)
		agent.load_state_dict(model, strict=True)
		agent.eval()
		torch.manual_seed(args.seed)

		stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
		folder = args.inference_output / stamp
		folder.mkdir(parents=True)
		if args.inference_compare_sim:
			if hybrid is None:
				raise ValueError("--inference-compare-sim requires a hybrid checkpoint.")
			if make_sim is None:
				from flight_sim.shared_rollout import SharedSim

				models = hybrid.get("models")
				if models is None:
					raise ValueError("This checkpoint does not contain hybrid.models. Pass the trainer's current SharedSim factory as make_sim.")

				def make_sim(pad_observation):
					mono = sum(part.resources.amount("MonoPropellant") for part in client.vessel.parts.all if part.decouple_stage < 1 and part.resources.has_resource("MonoPropellant"))
					sim_pad = {**pad_observation, "capsule_monopropellant": mono}
					return SharedSim(1, sim_pad, models, env.ascent_goal, env.episode_seconds)

			if args.inference_recorder == "nvidia":
				input("Focus KSP, start NVIDIA recording with Alt+F9, then return here and press Enter. ")
			try:
				metrics = evaluate_frozen_policy(agent, env, client, args, folder, checkpoint_path, make_sim, ffmpeg=ffmpeg, window_handle=window_handle, on_pair=on_pair)
			finally:
				if args.inference_recorder == "nvidia":
					print("Focus KSP and press Alt+F9 to stop recording.", flush=True)
			print(f"Paired flight comparison saved in {folder}", flush=True)
			return metrics
		print(f"Recording {args.inference_runs} KSP flights to {folder}", flush=True)
		summaries = []
		try:
			if args.inference_recorder == "nvidia":
				input("Focus KSP, start NVIDIA recording with Alt+F9, then return here and press Enter. ")
			for number in range(1, args.inference_runs + 1):
				result = record_flight(agent, env, client, args, folder / f"flight-{number:03d}.jsonl", number, checkpoint_path, ffmpeg, window_handle, pad=pad if number == 1 else None)
				summaries.append(result)
				print(f"Flight {number}: {result['reason']} | peak {result['peak_altitude_m']:.0f} m | return {result['episode_return']:.2f}", flush=True)
		finally:
			(folder / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
			if args.inference_recorder == "nvidia":
				print("Focus KSP and press Alt+F9 to stop recording. Find the clip in NVIDIA Gallery.", flush=True)
	finally:
		try:
			client.stop_controls()
		except Exception as error:
			print(f"Could not neutralize KSP controls: {error}", flush=True)
