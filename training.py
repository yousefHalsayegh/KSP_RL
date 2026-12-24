"""Shared-policy PPO training using already connected KSP workers."""

import json
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path, WindowsPath
from shutil import copyfile

import numpy as np
import torch
from tqdm import tqdm

from agent import PPOAgent
from client import CheckpointMismatch, KSPClient
from curriculum import AltitudeCurriculum
from environment import KSPEnvironment
from flight_sim.simulator import load_steering_models


def restore_training_state(agent, checkpoint, observation_names, expand_observations=False):
	loader = getattr(agent, "load_training_state", None)
	if loader is not None:
		return loader(checkpoint, observation_names, expand_observations=expand_observations)

	# Older local agent.py versions expose only standard PyTorch loading methods.
	names = list(observation_names)
	if int(checkpoint["observation_size"]) != agent.observation_size:
		raise ValueError("Checkpoint observation size changed. Restore the agent's observation-migration method before expanding an older checkpoint.")
	saved_names = checkpoint.get("observation_names")
	if saved_names is not None and list(saved_names) != names:
		raise ValueError("Checkpoint observation names/order do not match the environment.")
	agent.load_state_dict(checkpoint["model"])
	agent.optimizer.load_state_dict(checkpoint["optimizer"])
	return False


def record_curriculum_step(worker, reward, terminated, truncated, info):
	curriculum = worker.get("curriculum")
	if curriculum is None:
		return

	flight = worker["flight"]
	env = worker["env"]
	worker["curriculum_return"] += float(reward)
	episode_return = worker["curriculum_return"]
	observation = info.get("telemetry")
	done = terminated or truncated

	if observation is not None and not info.get("telemetry_stale"):
		viable = not done and observation["vertical_speed"] > 0 and observation["available_thrust"] > 0 and env.propellant_mass(observation) > 0 and not env.pending_stages

		def capture(name, destination):
			metadata = env.checkpoint_metadata()
			expected = metadata["expected"]
			expected["velocity"] = [float(value) for value in observation["velocity"]]
			worker["client"].capture_named_save(name, destination, save_dir=worker["save_dir"], sampled_ut=expected["ut"], expected=expected)
			return metadata

		curriculum.observe(flight, altitude=float(observation["altitude"]), viable=viable, episode_return=episode_return, capture=capture)

	if done:
		info["start_source"] = "checkpoint" if flight.start else "pad"
		info["start_checkpoint_id"] = flight.start["id"] if flight.start else None
		curriculum.finish(flight, episode_return=episode_return, reason=info.get("end_reason") or "truncated")


def reset_worker(worker):
	client = worker["client"]
	env = worker["env"]
	curriculum = worker.get("curriculum")

	if curriculum is None:
		client.resume_collection()
		state = env.reset()
		client.manual_control()
	else:
		while True:
			started = time.perf_counter()
			flight = curriculum.begin(worker["index"])

			try:
				if flight.start is None:
					observation = client.load_named_save("kerbal1_pad")
					state = env.reset_from_observation(observation)
				else:
					name = flight.start["id"]
					source = curriculum.directory / f"{name}.sfs"
					local_save = worker["save_dir"] / f"{name}.sfs"

					if not source.is_file():
						raise CheckpointMismatch(f"Checkpoint was removed: {source}")

					if not local_save.is_file():
						temporary = local_save.with_suffix(".sfs.tmp")
						try:
							copyfile(source, temporary)
							temporary.replace(local_save)
						except FileNotFoundError as error:
							if not source.is_file():
								raise CheckpointMismatch(f"Checkpoint was removed during copy: {source}") from error
							raise
						finally:
							temporary.unlink(missing_ok=True)

					metadata = flight.start["metadata"]
					observation = client.load_named_save(name, expected=metadata["expected"], save_path=local_save)
					state = env.reset_from_observation(observation, metadata)

				if not np.all(np.isfinite(state)):
					raise ValueError("Invalid observation after loading flight")

				curriculum.loaded(flight, float(observation["altitude"]), seconds=time.perf_counter() - started)
				worker["flight"] = flight
				worker["curriculum_return"] = 0.0
				break

			except CheckpointMismatch as error:
				curriculum.load_failed(flight, error)
				if flight.start is None:
					raise

				curriculum.discard_checkpoint(flight, error)
				tqdm.write(f"Worker {worker['index']}: discarded {flight.start['id']}; selecting a new start. {error}")
				continue

			except Exception as error:
				curriculum.load_failed(flight, error)
				raise

	if not np.all(np.isfinite(state)):
		raise ValueError(f"Worker {worker['index']} returned an invalid reset state")
	return state.copy()


def step_worker(worker, action):
	state, reward, terminated, truncated, info = worker["env"].step(action)
	if not np.all(np.isfinite(state)) or not np.isfinite(reward):
		raise ValueError(f"Worker {worker['index']} returned an invalid transition")

	final_state = state.copy()
	record_curriculum_step(worker, reward, terminated, truncated, info)
	following_state = reset_worker(worker) if terminated or truncated else state.copy()

	return final_state, float(reward), bool(terminated), bool(truncated), info, following_state


def collect_rollout(agent, workers, executor, steps, on_step=None, *, worker_timeout=120.0, on_transition=None):
	count = len(workers)
	size = agent.observation_size
	actions = agent.log_std.numel()
	rollout = {
		"states": np.empty((steps, count, size), dtype=np.float32),
		"raw_actions": np.empty((steps, count, actions), dtype=np.float32),
		"old_log_probabilities": np.empty((steps, count), dtype=np.float32),
		"rewards": np.empty((steps, count), dtype=np.float32),
		"values": np.empty((steps, count), dtype=np.float32),
		"next_values": np.full((steps, count), np.nan, dtype=np.float32),
		"terminated": np.empty((steps, count), dtype=bool),
		"truncated": np.empty((steps, count), dtype=bool),
	}
	agent.eval()
	pending = {}
	offline = set()

	def schedule(i, t, operation, function, *args):
		deadline = time.monotonic() + worker_timeout
		future = executor.submit(function, *args)
		pending[future] = (i, t, operation, deadline)

	def submit(i, t):
		worker = workers[i]
		decision = agent.act(worker["state"])
		rollout["states"][t, i] = worker["state"]
		rollout["raw_actions"][t, i] = decision["raw_action"]
		rollout["old_log_probabilities"][t, i] = decision["log_probability"]
		rollout["values"][t, i] = decision["value"]
		if t > 0 and np.isnan(rollout["next_values"][t - 1, i]):
			rollout["next_values"][t - 1, i] = decision["value"]
		if on_transition is not None:
			worker["calibration_action"] = decision["action"]
		schedule(i, t, "step/reset", step_worker, worker, decision["action"])

	for i, worker in enumerate(workers):
		schedule(i, 0, "resume", worker["client"].resume_collection)

	request_dir = Path(__file__).resolve().parent
	next_scan = 0.0
	while pending:
		ready, _ = wait(pending, return_when=FIRST_COMPLETED, timeout=min(1.0, worker_timeout))
		now = time.monotonic()
		scan = now >= next_scan
		if scan:
			next_scan = now + 0.5
		for future, (i, t, operation, deadline) in list(pending.items()):
			worker = workers[i]
			request = request_dir / f"restart-worker-{worker['index']}.request"
			manual = scan and request.is_file()
			if not manual and (future.done() or now < deadline):
				continue
			if worker.get("process") is None:
				raise RuntimeError(f"Worker {worker['index']} needs a restart but --reuse-games supplied no owned process. Launch under trainer supervision for automatic restart.")
			ready.discard(future)
			if manual:
				request.unlink(missing_ok=True)
			del pending[future]
			worker["old_future"] = future
			worker = workers[i]
			offline.add(i)
			worker["offline"] = True
			tqdm.write(f"Worker {worker['index']} offline: {operation} restart requested (manual={manual}, elapsed={now - deadline + worker_timeout:.1f}s) at slot {t + 1}/{steps}")
			process = worker.get("process")
			if process is not None and process.poll() is None:
				process.terminate()
		rewards, infos, finished = [], [], []
		for future in ready:
			i, t, operation, _ = pending.pop(future)
			if operation == "resume":
				future.result()
				submit(i, 0)
				continue
			if operation == "pause":
				future.result()
				continue
			worker = workers[i]
			final_state, reward, terminated, truncated, info, following_state = future.result()
			rollout["rewards"][t, i] = reward
			rollout["terminated"][t, i] = terminated
			rollout["truncated"][t, i] = truncated
			if terminated:
				rollout["next_values"][t, i] = 0.0
			elif truncated:
				# Bootstrap from the final state, never from the next episode.
				rollout["next_values"][t, i] = agent.estimate_value(final_state)
			if on_transition is not None:
				on_transition(worker, info, terminated or truncated)
			worker["state"] = following_state
			worker["episode_return"] += reward
			worker["episode_steps"] += 1
			rewards.append(reward)
			infos.append(info)
			if terminated or truncated:
				finished.append(
					{"worker": worker["index"], "return": worker["episode_return"], "length": worker["episode_steps"], "success": bool(info.get("success", False)), "reason": info.get("end_reason")}
				)
				worker["episode_return"] = 0.0
				worker["episode_steps"] = 0

			if t + 1 < steps:
				# Give this worker its next action without waiting for other games.
				submit(i, t + 1)
			else:
				# Its rollout is complete. Hold this game at the update boundary
				# while other workers finish collecting their own quotas.
				schedule(i, t, "pause", setattr, worker["connection"].krpc, "paused", True)

		if on_step is not None and len(rewards) > 0:
			on_step(np.asarray(rewards, dtype=np.float32), infos, finished)

	if offline:
		keep = [i for i in range(count) if i not in offline]
		if not keep:
			return None
		rollout = {key: array[:, keep] for key, array in rollout.items()}
	return rollout


def prepare_update(agent, workers, rollout, gamma, gae_lambda):
	# Caller pauses all games before this function and the optimizer update.
	for i, worker in enumerate(workers):
		if np.isnan(rollout["next_values"][-1, i]):
			rollout["next_values"][-1, i] = agent.estimate_value(worker["state"])

	advantages, returns = [], []
	for i in range(len(workers)):
		worker_advantages, worker_returns = agent.compute_gae(
			rewards=rollout["rewards"][:, i],
			values=rollout["values"][:, i],
			next_values=rollout["next_values"][:, i],
			terminated=rollout["terminated"][:, i],
			truncated=rollout["truncated"][:, i],
			gamma=gamma,
			gae_lambda=gae_lambda,
		)
		advantages.append(worker_advantages)
		returns.append(worker_returns)

	# Time-major order must match across every flattened array.
	return {
		"states": rollout["states"].reshape(-1, agent.observation_size),
		"raw_actions": rollout["raw_actions"].reshape(-1, agent.log_std.numel()),
		"old_log_probabilities": rollout["old_log_probabilities"].reshape(-1),
		"advantages": torch.stack(advantages, dim=1).reshape(-1),
		"returns": torch.stack(returns, dim=1).reshape(-1),
	}


def prepare_sim_update(agent, rollout, gamma, gae_lambda):
	# Compute independently per flight while keeping one fixed-size CPU batch.
	rewards = rollout["rewards"]
	values = rollout["values"]
	term, trunc = rollout["terminated"], rollout["truncated"]
	advantages = np.empty_like(rewards)
	tail = np.zeros(rewards.shape[1], dtype=np.float32)
	for i in reversed(range(len(rewards))):
		delta = rewards[i] + gamma * rollout["next_values"][i] * ~term[i] - values[i]
		tail = delta + gamma * gae_lambda * ~(term[i] | trunc[i]) * tail
		advantages[i] = tail
	return dict(
		states=rollout["states"].reshape(-1, agent.observation_size),
		raw_actions=rollout["raw_actions"].reshape(-1, agent.log_std.numel()),
		old_log_probabilities=rollout["old_log_probabilities"].ravel(),
		advantages=advantages.ravel(),
		returns=(advantages + values).ravel(),
	)


def save_checkpoint(path, agent, env, args, counters, wandb_metadata, curriculum):
	numpy_rng = np.random.get_state()
	payload = {
		"model": agent.state_dict(),
		"optimizer": agent.optimizer.state_dict(),
		"observation_size": agent.observation_size,
		"observation_names": env.observation_names,
		"action_size": agent.log_std.numel(),
		"hidden_size": agent.actor[0].out_features,
		"wandb": wandb_metadata,
		"config": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
		"rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if agent.device.type == "cuda" else [], "numpy": [numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]]},
		**({"curriculum": curriculum.state_dict()} if curriculum is not None else {}),
		**counters,
	}
	temporary = path.with_suffix(path.suffix + ".tmp")
	torch.save(payload, temporary)
	temporary.replace(path)


def train(args, workers, relaunch=None):
	"""Train one policy; connections remain owned by the launcher."""
	if not workers:
		raise ValueError("At least one connected worker is required.")
	if args.device.startswith("cuda") and not torch.cuda.is_available():
		raise RuntimeError("CUDA was requested but is unavailable.")
	if min(args.updates, args.rollout_steps, args.epochs, args.batch_size) <= 0:
		raise ValueError("Updates, rollout steps, epochs and batch size must be positive.")

	path = Path(f"models/{args.checkpoint}")
	path.parent.mkdir(parents=True, exist_ok=True)
	checkpoint = None
	if getattr(args, "hybrid", False) and path.exists() and not args.resume:
		raise FileExistsError(f"{path} exists. Use --resume or choose a new checkpoint name.")
	if args.resume:
		with torch.serialization.safe_globals([WindowsPath]):
			checkpoint = torch.load(path, map_location="cpu", weights_only=True)
	if checkpoint is not None:
		for name in ("model", "optimizer", "observation_size", "completed_updates", "total_steps"):
			if name not in checkpoint:
				raise ValueError(f"Checkpoint is missing {name}.")
		for name in ("seed", "rollout_steps", "episode_seconds", "epochs", "batch_size", "learning_rate", "gamma", "gae_lambda"):
			if name in checkpoint.get("config", {}):
				setattr(args, name, checkpoint["config"][name])
		if checkpoint.get("hybrid") is not None:
			saved_count = checkpoint.get("config", {}).get("calibration_flights", args.calibration_flights)
			if saved_count != args.calibration_flights:
				raise ValueError("Keep --calibration-flights unchanged when resuming a hybrid run.")
		if checkpoint.get("action_size", 5) != 5:
			raise ValueError("Checkpoint must use five actions.")

	np.random.seed(args.seed)
	torch.manual_seed(args.seed)
	saved = checkpoint or {}
	total_steps = int(saved.get("total_steps", 0))
	episode_count = int(saved.get("episode_count", 0))
	successful_episodes = int(saved.get("successful_episodes", 0))
	start_update = int(saved.get("completed_updates", 0))
	elapsed = float(saved.get("elapsed_seconds", 0.0))
	wandb_metadata = dict(saved.get("wandb") or {})
	run, completed = None, False
	curriculum = None
	calibration_limit = getattr(args, "calibration_flights", 0)
	calibration_count = int(saved.get("calibration_count", 0))
	hybrid = getattr(args, "hybrid", False)
	hybrid_state = saved.get("hybrid")
	if hybrid != (hybrid_state is not None) and checkpoint is not None:
		raise ValueError("Resume with the same training mode and a compatible checkpoint.")
	milestones = (5000, 20000, 40000, 70000)
	phase = hybrid_state["phase"] if hybrid_state else "initial_live"
	level = hybrid_state["level"] if hybrid_state else 0
	block = hybrid_state["block"] if hybrid_state else 0
	block_successes = hybrid_state["successes"] if hybrid_state else 0
	models = hybrid_state["models"] if hybrid_state else (load_steering_models() if hybrid else {})
	simulation = None
	calibration_root = path.with_suffix("") / "live_calibration"
	calibration_dir = calibration_root / f"block-{block:04d}" if hybrid else calibration_root

	def capture_transition(worker, info, done):
		nonlocal calibration_count, block_successes
		if calibration_count >= calibration_limit:
			return
		index = worker["index"]
		temporary = calibration_dir / f"worker-{index}.tmp"
		observation = info.get("telemetry", {})
		if not info.get("telemetry_stale", False):
			fields = (
				"stage",
				"dt",
				"ut",
				"rotation",
				"angular_velocity",
				"altitude",
				"vertical_speed",
				"horizontal_speed",
				"dynamic_pressure",
				"thrust",
				"mass",
				"liquid_fuel",
				"oxidizer",
				"solid_fuel",
			)
			if all(name in observation for name in fields):
				row = {name: observation[name] for name in fields}
				row["action"] = np.asarray(worker["calibration_action"]).tolist()
				with temporary.open("a", encoding="utf-8") as stream:
					stream.write(json.dumps(row, allow_nan=False) + "\n")
		if done:
			calibration_count += 1
			block_successes += int(info.get("end_reason") == "ascent_goal")
			# Preserve failed flights in the count, even without usable telemetry.
			temporary.touch(exist_ok=True)
			temporary.replace(calibration_dir / f"flight-{calibration_count:04d}.jsonl")

	if calibration_limit:
		calibration_dir.mkdir(parents=True, exist_ok=True)
		for temporary in calibration_dir.glob("worker-*.tmp"):
			temporary.unlink()
		# Flights beyond the checkpoint belong to an interrupted update.
		for flight in calibration_dir.glob("flight-*.jsonl"):
			if int(flight.stem.removeprefix("flight-")) > calibration_count:
				flight.unlink()

	try:
		if args.curriculum_dir is not None:
			for worker in workers:
				if not hasattr(worker["connection"], "checkpoint_control"):
					raise RuntimeError(f"Worker {worker['index']} has no CheckpointControl service. Install the checkpoint hook DLL and restart KSP.")
			print(f"Episode starts: {'launchpad' if args.curriculum_dir is None else args.curriculum_dir}", flush=True)
			curriculum = AltitudeCurriculum(args.curriculum_dir, pad_workers=(0, 1), window=10)
			if "curriculum" in saved:
				curriculum.restore(saved["curriculum"])

		def bind(worker):
			if calibration_limit:
				(calibration_dir / f"worker-{worker['index']}.tmp").unlink(missing_ok=True)
			worker["curriculum"] = curriculum
			client = worker.get("client")
			if client is None:
				started = time.monotonic()
				print(f"[startup] Worker {worker['index']}: binding client", flush=True)
				client = KSPClient(connection=worker["connection"], recovery_save="kerbal1_pad")
				print(f"[startup] Worker {worker['index']}: bound in {time.monotonic() - started:.1f}s", flush=True)
				worker["client"] = client
			worker["env"] = KSPEnvironment(client, task="orbit", episode_seconds=args.episode_seconds, shared_ascent=hybrid)
			if hybrid and level < len(milestones):
				worker["env"].ascent_goal = milestones[level]
			worker["state"] = reset_worker(worker)
			worker["episode_return"], worker["episode_steps"] = 0.0, 0

		registry = workers
		for worker in workers:
			bind(worker)

		env = workers[0]["env"]
		args.environment = env.reward_configuration()
		if hybrid:
			pad = env.previous_observation.copy()
			pad["capsule_monopropellant"] = sum(part.resources.amount("MonoPropellant") for part in env.client.vessel.parts.all if part.decouple_stage < 1 and "MonoPropellant" in part.resources.names)
		for worker in workers:
			if worker["env"].observation_names != env.observation_names:
				raise ValueError("Workers have different observation layouts.")
		agent = PPOAgent(observation_size=len(env.last_state), action_size=5, hidden_size=saved.get("hidden_size", 64), device=args.device, learning_rate=args.learning_rate)
		if checkpoint is not None:
			expanded = restore_training_state(agent, checkpoint, env.observation_names, expand_observations=args.expand_observations)
			if expanded:
				backup = path.with_name(path.stem + ".before-stage-inputs" + path.suffix)
				if not backup.exists():
					shutil.copy2(path, backup)
			args.learning_rate = agent.optimizer.param_groups[0]["lr"]
			rng = saved.get("rng", {})
			if "torch" in rng:
				torch.set_rng_state(rng["torch"])
			if "numpy" in rng:
				state = rng["numpy"]
				np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
			if agent.device.type == "cuda" and rng.get("cuda"):
				if len(rng["cuda"]) == torch.cuda.device_count():
					torch.cuda.set_rng_state_all(rng["cuda"])

		wandb_offset = 0
		if args.wandb:
			import wandb

			run_id = wandb_metadata.get("id") or args.wandb_run_id
			if run_id and not args.resume:
				raise ValueError("Continuing a W&B run requires --resume.")
			if args.resume and args.wandb_mode != "online":
				raise ValueError("W&B resume requires online mode.")
			if args.resume and not run_id and saved.get("config", {}).get("wandb", False):
				raise ValueError("Checkpoint has no W&B ID; supply --wandb-run-id.")
			run = wandb.init(
				project=wandb_metadata.get("project") or args.wandb_project,
				entity=wandb_metadata.get("entity") or args.wandb_entity,
				name=args.wandb_name,
				mode=args.wandb_mode,
				config=None if run_id else vars(args),
				id=run_id,
				resume="must" if run_id else None,
			)
			wandb_metadata = {"id": run.id, "project": run.project, "entity": run.entity}
			wandb_offset = max(0, int(run.step) - total_steps)

		training_start = time.monotonic() - elapsed
		samples_per_update = args.rollout_steps * len(workers)
		print(f"Shared {agent.device} policy; {samples_per_update} transitions per update.")
		with ThreadPoolExecutor(max_workers=len(workers)) as executor, tqdm(total=args.updates * samples_per_update, desc="Collecting", unit="transition") as progress:
			for update_index in range(start_update, start_update + args.updates):
				if hybrid and phase == "complete":
					break
				if hybrid and phase == "sim":
					from flight_sim.shared_rollout import SharedSim

					if simulation is None:
						simulation = SharedSim(args.sim_workers, pad, models, milestones[level], args.episode_seconds)
						if simulation.envs[0].observation_names != env.observation_names:
							raise ValueError("Sim and KSP observation schemas differ.")
					rollout, successes, finished, components = simulation.collect(agent, args.sim_rollout_steps)
					batch = prepare_sim_update(agent, rollout, args.gamma, args.gae_lambda)
					metrics = agent.update(**batch, epochs=args.epochs, batch_size=args.batch_size)
					total_steps += rollout["rewards"].size
					if successes:
						phase = "live"
						simulation = None
					save_checkpoint(
						path,
						agent,
						env,
						args,
						{
							"total_steps": total_steps,
							"completed_updates": update_index + 1,
							"episode_count": episode_count,
							"successful_episodes": successful_episodes,
							"elapsed_seconds": time.monotonic() - training_start,
							"calibration_count": calibration_count,
							"hybrid": dict(phase=phase, level=level, block=block, successes=block_successes, models=models),
						},
						wandb_metadata,
						curriculum,
					)
					if run is not None:
						run.log(
							{
								"train/environment_steps": total_steps,
								"sim/goal_m": milestones[level],
								"sim/finished": finished,
								"sim/successes": successes,
								"sim/reward_mean": float(rollout["rewards"].mean()),
								**{f"sim/reward/{k}": -v if k.endswith("_penalty") else v for k, v in components.items()},
								**{f"sim/ppo/{k}": v for k, v in metrics.items() if v is not None},
							},
							step=total_steps + wandb_offset,
						)
					tqdm.write(f"Sim update {update_index + 1}: {successes}/{finished} flights reached {milestones[level]} m")
					del rollout, batch
					continue
				for slot, old in enumerate(registry):
					if not old.get("offline") or not old["old_future"].done():
						continue
					old["process"].wait(timeout=10)
					new = relaunch(old["index"])
					registry[slot] = new
					bind(new)
					tqdm.write(f"Worker {new['index']} restarted and ready.")
				workers = [w for w in registry if not w.get("offline")]
				if not workers:
					raise RuntimeError("No live workers and retired collection calls have not exited.")
				for worker in workers:
					if worker.pop("needs_hybrid_reset", False):
						worker["state"] = reset_worker(worker)
						worker["episode_return"], worker["episode_steps"] = 0.0, 0
				collection_start = time.perf_counter()
				finished_episodes = []

				def on_step(rewards, infos, finished):
					nonlocal total_steps, episode_count, successful_episodes
					total_steps += len(rewards)
					finished_episodes.extend(finished)
					log = {"train/environment_steps": total_steps, "train/elapsed_seconds": time.monotonic() - training_start, "rollout/reward": float(np.mean(rewards))}
					names = set().union(*(info.get("reward_components", {}) for info in infos))
					for name in names:
						value = np.mean([info.get("reward_components", {}).get(name, 0.0) for info in infos])
						log[f"{'ksp/' if hybrid else ''}reward/{name}"] = -float(value) if name.endswith("_penalty") else float(value)
					for episode in finished:
						episode_count += 1
						successful_episodes += int(episode["success"])
						tqdm.write(f"Worker {episode['worker']} episode: {episode['reason']} | return={episode['return']:.3f} | length={episode['length']}")
					if finished:
						log.update(
							{
								"episode/return_mean": float(np.mean([e["return"] for e in finished])),
								"episode/length_mean": float(np.mean([e["length"] for e in finished])),
								"episode/success_rate": successful_episodes / episode_count,
								"train/episodes": episode_count,
							}
						)
					for name in ("altitude", "apoapsis", "periapsis"):
						values = [
							float(info["telemetry"][name]) for info in infos if not info.get("telemetry_stale", False) and name in info.get("telemetry", {}) and np.isfinite(info["telemetry"][name])
						]

						if values:
							log[f"telemetry/{name}"] = float(np.mean(values))
					if run is not None:
						run.log(log, step=total_steps + wandb_offset)
					progress.update(len(rewards))

				rollout = collect_rollout(
					agent, workers, executor, args.rollout_steps, on_step, worker_timeout=args.worker_timeout, on_transition=capture_transition if calibration_count < calibration_limit else None
				)
				workers = [worker for worker in workers if not worker.get("offline")]
				if rollout is None:
					continue
				samples_per_update = rollout["rewards"].size
				collection_seconds = time.perf_counter() - collection_start
				try:
					progress.set_description("Updating PPO")
					if agent.device.type == "cuda":
						torch.cuda.synchronize(agent.device)
					update_start = time.perf_counter()
					batch = prepare_update(agent, workers, rollout, args.gamma, args.gae_lambda)
					metrics = agent.update(**batch, epochs=args.epochs, batch_size=args.batch_size)
					if agent.device.type == "cuda":
						torch.cuda.synchronize(agent.device)
					update_seconds = time.perf_counter() - update_start
					phase_report = None
					if hybrid and calibration_count >= calibration_limit:
						from flight_sim.live_calibration import fit_live_flights

						report = fit_live_flights(calibration_dir, models)
						(calibration_dir / "steering_fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
						models.update({str(stage): result["model"] for stage, result in report.items() if result["accepted"]})
						goal = milestones[level]
						passed = phase == "live" and 5 * block_successes >= 4 * calibration_limit
						phase_report = {
							"ksp/milestone_m": goal,
							"ksp/milestone_success_rate": block_successes / calibration_limit,
							"ksp/milestone_passed": int(passed),
							**{f"calibration/stage_{stage}_accepted": int(item["accepted"]) for stage, item in report.items()},
						}
						tqdm.write(f"{phase}: {block_successes}/{calibration_limit} KSP flights reached {goal} m")
						if passed:
							level += 1
						phase = "complete" if level == len(milestones) else ("sim" if "5" in models else "initial_live")
						if phase == "initial_live":
							tqdm.write("Collecting another live block to establish a usable stage-5 steering fit.")
						calibration_count = block_successes = 0
						block += 1
						calibration_dir = calibration_root / f"block-{block:04d}"
						calibration_dir.mkdir(parents=True, exist_ok=True)
						for worker in workers:
							worker["env"].ascent_goal = milestones[min(level, len(milestones) - 1)]
							worker["needs_hybrid_reset"] = True
					save_checkpoint(
						path,
						agent,
						env,
						args,
						{
							"total_steps": total_steps,
							"completed_updates": update_index + 1,
							"episode_count": episode_count,
							"successful_episodes": successful_episodes,
							"elapsed_seconds": time.monotonic() - training_start,
							"worker_count": len(workers),
							"calibration_count": calibration_count,
							**({"hybrid": dict(phase=phase, level=level, block=block, successes=block_successes, models=models)} if hybrid else {}),
						},
						wandb_metadata,
						curriculum,
					)
					if run is not None:
						run.log(
							{
								"train/update": update_index + 1,
								"train/environment_steps": total_steps,
								"train/elapsed_seconds": time.monotonic() - training_start,
								"train/update_seconds": update_seconds,
								"rollout/collection_seconds": collection_seconds,
								"rollout/reward_mean": float(rollout["rewards"].mean()),
								"rollout/episodes_finished": len(finished_episodes),
								**{f"ppo/{name}": value for name, value in metrics.items() if value is not None},
								**(curriculum.wandb_metrics() if curriculum is not None else {}),
								**(phase_report or {}),
							},
							step=total_steps + wandb_offset + 1,
						)
						# Reserve the history step used by the update log.
						wandb_offset += 1
					if not hybrid and calibration_limit and calibration_count >= calibration_limit:
						from flight_sim.live_calibration import fit_live_flights

						report = fit_live_flights(calibration_dir)
						report_path = calibration_dir / "steering_fit.json"
						report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
						if run is not None:
							run.log(
								{"calibration/completed_flights": calibration_count, **{f"calibration/stage_{stage}_accepted": int(result["accepted"]) for stage, result in report.items()}},
								step=total_steps + wandb_offset + 1,
							)
						tqdm.write(f"Live calibration complete: {calibration_count} flights; {report_path}")
						break
					tqdm.write(f"Update {update_index + 1}: samples={samples_per_update} | collection={collection_seconds:.1f}s | update={update_seconds:.2f}s")
				finally:
					progress.set_description("Collecting")
		completed = True
	except KeyboardInterrupt:
		tqdm.write("Interrupted; the latest completed-update checkpoint is preserved.")
	finally:
		for worker in workers:
			if worker.get("client") is not None and not worker.get("offline"):
				try:
					worker["connection"].krpc.paused = True
				except Exception as error:
					tqdm.write(f"Worker {worker['index']} could not pause during cleanup: {error}")
		try:
			if run is not None:
				run.finish(exit_code=0 if completed else 1)
		finally:
			if curriculum is not None:
				curriculum.close()
