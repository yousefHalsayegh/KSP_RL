"""Shared-policy PPO training using already connected KSP workers."""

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


def bind_worker_client(worker, *, recover_to_pad, timeout=45.0):
	connection = worker["connection"]
	sc = connection.space_center
	connection.krpc.paused = False

	deadline = time.monotonic() + timeout
	pad_requested = False
	last_error = None

	while time.monotonic() < deadline:
		try:
			# After requesting the pad, wait for that flight before binding.
			if pad_requested:
				vessel = sc.active_vessel
				if vessel is None or vessel.situation != sc.VesselSituation.pre_launch:
					time.sleep(0.1)
					continue

			client = KSPClient(connection=connection)

		except connection.krpc.ObjectDestroyedException as exc:
			last_error = exc
		except RuntimeError as exc:
			if not any(message in str(exc) for message in ("The vessel has no parts.", "No active vessel yet.")):
				raise
			last_error = exc
		else:
			if pad_requested:
				tqdm.write(f"Worker {worker['index']}: rebound on the launchpad.")
			return client

		if recover_to_pad and not pad_requested:
			tqdm.write(f"Worker {worker['index']}: loading kerbal1_pad on the existing connection.")
			sc.load("kerbal1_pad")
			pad_requested = True

		time.sleep(0.1)

	raise TimeoutError(f"Worker {worker['index']}: could not bind a usable vessel (pad load requested={pad_requested}).") from last_error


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
			worker["client"].capture_named_save(name, destination, save_dir=worker["save_dir"], sampled_ut=metadata["expected"]["ut"])
			return metadata

		curriculum.observe(flight, altitude=float(observation["altitude"]), viable=viable, episode_return=episode_return, capture=capture)

	if done:
		info["start_source"] = "checkpoint" if flight.start else "pad"
		info["start_checkpoint_id"] = flight.start["id"] if flight.start else None
		curriculum.finish(flight, episode_return=episode_return, reason=info.get("end_reason") or "truncated")


def reset_worker(worker):
	worker["connection"].krpc.paused = False
	client = worker["client"]
	env = worker["env"]
	curriculum = worker.get("curriculum")

	if curriculum is None:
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
					observation = client.load_named_save(name, expected=metadata["expected"])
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


def collect_rollout(agent, workers, executor, steps, on_step=None):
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

	def submit(i, t):
		worker = workers[i]
		decision = agent.act(worker["state"])
		rollout["states"][t, i] = worker["state"]
		rollout["raw_actions"][t, i] = decision["raw_action"]
		rollout["old_log_probabilities"][t, i] = decision["log_probability"]
		rollout["values"][t, i] = decision["value"]
		if t > 0 and np.isnan(rollout["next_values"][t - 1, i]):
			rollout["next_values"][t - 1, i] = decision["value"]
		future = executor.submit(step_worker, worker, decision["action"])
		pending[future] = (i, t)

	for i, worker in enumerate(workers):
		worker["connection"].krpc.paused = False
		submit(i, 0)

	while pending:
		ready, _ = wait(pending, return_when=FIRST_COMPLETED)
		rewards, infos, finished = [], [], []
		for future in ready:
			i, t = pending.pop(future)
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
				worker["connection"].krpc.paused = True

		if on_step is not None:
			on_step(np.asarray(rewards, dtype=np.float32), infos, finished)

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


def train(args, workers):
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
	try:
		if args.curriculum_dir is not None:
			curriculum = AltitudeCurriculum(args.curriculum_dir, pad_workers=(0, 1), window=10)
			if "curriculum" in saved:
				curriculum.restore(saved["curriculum"])

		for worker in workers:
			worker["curriculum"] = curriculum
			client = worker.get("client")
			if client is None:
				client = KSPClient(connection=worker["connection"])
				worker["client"] = client
			worker["connection"].krpc.paused = False
			worker["env"] = KSPEnvironment(client, task="orbit", episode_seconds=args.episode_seconds)
			worker["state"] = reset_worker(worker)
			worker["episode_return"], worker["episode_steps"] = 0.0, 0

		env = workers[0]["env"]
		args.environment = env.reward_configuration()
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
						log[f"reward/{name}"] = -float(value) if name.endswith("_penalty") else float(value)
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

				rollout = collect_rollout(agent, workers, executor, args.rollout_steps, on_step)
				collection_seconds = time.perf_counter() - collection_start
				try:
					for worker in workers:
						worker["connection"].krpc.paused = True
					progress.set_description("Updating PPO")
					if agent.device.type == "cuda":
						torch.cuda.synchronize(agent.device)
					update_start = time.perf_counter()
					batch = prepare_update(agent, workers, rollout, args.gamma, args.gae_lambda)
					metrics = agent.update(**batch, epochs=args.epochs, batch_size=args.batch_size)
					if agent.device.type == "cuda":
						torch.cuda.synchronize(agent.device)
					update_seconds = time.perf_counter() - update_start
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
							},
							step=total_steps + wandb_offset + 1,
						)
						# Reserve the history step used by the update log.
						wandb_offset += 1
					tqdm.write(f"Update {update_index + 1}: samples={samples_per_update} | collection={collection_seconds:.1f}s | update={update_seconds:.2f}s")
				finally:
					for worker in workers:
						worker["connection"].krpc.paused = False
					progress.set_description("Collecting")
		completed = True
	except KeyboardInterrupt:
		tqdm.write("Interrupted; the latest completed-update checkpoint is preserved.")
	finally:
		for worker in workers:
			client = worker.get("client")
			if client is None:
				client = bind_worker_client(worker, recover_to_pad=args.curriculum_dir is not None)
				worker["client"] = client
		if run is not None:
			run.finish(exit_code=0 if completed else 1)
		if curriculum is not None:
			curriculum.close()


# Batched ascent collection and KSP transfer.
import json
import os

from flight_sim.simulator import Batch, Task, DT, FIELDS, LEVELS, NAMES, manual_model, real_axes, surface
from flight_sim.manual_response import body_rate


class Real(Task):
    def __init__(self, args):
        import krpc
        from client import KSPClient
        super().__init__(1)
        self.save = "kerbal1_pad"
        self.conn = krpc.connect(name="Ascent PPO", rpc_port=args.base_rpc_port, stream_port=args.base_rpc_port+1)
        try:
            self.client = KSPClient(connection=self.conn, recovery_save=self.save)
        except BaseException:
            self.conn.close()
            raise
        self.trace = None

    def raw(self):
        return np.r_[[self.obs[k] for k in FIELDS], *real_axes(self.obs,self.north)][None,:]

    def reset(self, mask):
        self.conn.krpc.paused = False
        self.obs = self.client.load_named_save(self.save)
        if self.obs["stage"] != 6 or self.client.vessel.name != "Kerbal 1":
            raise ValueError("Expected a full Kerbal 1 on the launchpad")
        self.client.manual_control()
        self.north=surface(self.obs)[1]
        self.reset_task(mask, self.raw()[:,0])
        self.airborne = False
        return self.encode(self.raw())

    def step(self, actions):
        c = self.client
        throttle, controls, fire = self.controls(actions)
        ut = c.sc.ut
        if self.trace is not None:
            self.trace.append(dict(type="command", ut=ut, throttle=float(throttle[0]),
                                   manual_inputs=controls[0].tolist(), stage_requested=bool(fire[0]), direction_surface=None))
        try:
            if fire[0] and self.obs["stage"] > 0:
                c.activate_next_stage()
            self.obs = c.step(float(throttle[0]), *map(float,controls[0]), duration=DT, manual=True)
        except (RuntimeError, self.conn.krpc.ObjectDestroyedException):
            if c.vessel_exists():
                raise
            return self.finish(self.raw(), DT, np.array([True]))
        if self.trace is not None:
            self.trace.append(dict(type="sample", telemetry=self.sample()))
        situation = self.obs["situation"].name
        ground = situation in ("landed", "splashed", "pre_launch")
        failed = self.obs["mass"] <= 0 or (ground and self.airborne)
        self.airborne |= not ground
        return self.finish(self.raw(), max(0, self.obs["dt"]), np.array([failed]))

    def sample(self):
        return {k:self.obs[k] for k in (*FIELDS,"ut","mass","apoapsis","thrust","rotation","position","velocity","angular_velocity")}

    def close(self):
        try:
            self.conn.krpc.paused = True
        finally:
            self.conn.close()


def score_ascent_response(path,model,scales):
    with path.open() as f:
        rows=[json.loads(line) for line in f]
    samples=[r["telemetry"] for r in rows if r["type"]=="sample"]
    # Replay issued inputs at their actual times. Compare signed body rates
    # only during the powered stack for which this response was measured.
    events=sorted([(s["ut"],0,s) for s in samples]+[(r["ut"],1,r) for r in rows if r["type"]=="command"],
                  key=lambda item:item[:2])
    active=False
    previous=events[0][0]
    control=np.zeros(3)
    d=np.asarray(model["damping"])
    err=np.zeros(len(scales))
    duration=0.
    elapsed=0.
    for t,command,row in events:
        dt=t-previous
        previous=t
        if active:
            drive=(control@np.asarray(model["gain"]))*scales[:,None]+model["bias"]
            pred=pred*np.exp(-d*dt)+drive*(-np.expm1(-d*dt)/d)
            elapsed+=dt
        if command:
            control=np.asarray(row["manual_inputs"])
        elif row["stage"]==5:
            actual=body_rate(row)
            if active:
                err+=elapsed*np.square(pred-actual).sum(axis=1)
                duration+=elapsed
            else:
                pred=np.tile(actual,(len(scales),1))
            elapsed=0.
            active=True
        else:
            active=False
    return err/duration if duration>0 else None


def tune(folder,model):
    scales=np.array([1.,.8,.9,1.1,1.25])
    scores=[score_ascent_response(folder/f"trial_{i}.jsonl",model,scales) for i in range(3)]
    if any(s is None for s in scores):
        return model
    training=np.mean(scores[:2],axis=0)
    i=int(np.argmin(training))
    accepted=bool(training[i]<training[0] and scores[2][i]<scores[2][0])
    (folder/"fit.json").write_text(json.dumps(dict(scale=float(scales[i]),accepted=accepted,
        heldout_before=float(scores[2][0]),heldout_after=float(scores[2][i])),indent=2))
    if accepted:
        return {**model,"gain":(np.asarray(model["gain"])*scales[i]).tolist()}
    return model


def save_ascent(path, agent, update, steps, level, model, wandb_metadata):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=agent.state_dict(), optimizer=agent.optimizer.state_dict(),
                    contract="ascent_manual_v1", dynamics=model, wandb=wandb_metadata, update=update, steps=steps, level=level), tmp)
    os.replace(tmp, path)


@torch.no_grad()
def sample(agent, obs, noise=None):
    state = agent.tensor(obs)
    dist = agent.distribution(state)
    raw = dist.sample() if noise is None else dist.mean + dist.stddev * agent.tensor(noise)
    return (raw.tanh().cpu().numpy(), state, raw, agent.action_log_probability(dist,raw),
            agent.critic(state).squeeze(-1))


def flight(agent, env, target, seed):
    obs = env.reset(np.ones(1,bool))
    if isinstance(env, Real):
        env.trace = [dict(type="sample", telemetry=env.sample())]
    rng = np.random.default_rng(seed) if seed is not None else None
    while True:
        if rng is None:
            with torch.no_grad():
                action = agent.distribution(agent.tensor(obs)).mean.tanh().cpu().numpy()
        else:
            action = sample(agent, obs, rng.standard_normal((1,5)))[0]
        obs, _, term, trunc = env.step(action)
        raw = env.raw()[0]
        if raw[0] >= target or term[0] or trunc[0]:
            return dict(reached=bool(raw[0]>=target), seconds=float(env.age[0]),
                        peak_m=float(env.high[0]), **dict(zip(FIELDS, map(float,raw))))


def check(agent, args, goal, update, model):
    sim = Batch(1,model)
    forecasts = [flight(agent,sim,goal,args.seed+i) for i in range(3)]
    if not all(f["reached"] for f in forecasts):
        print(f"{goal} m held: frozen policy reached it in {sum(f['reached'] for f in forecasts)}/3 sim flights.",flush=True)
        return False,model
    base = args.out/"paired_flights"
    folder = base / f"milestone_{goal}_{time.time_ns()}"
    folder.mkdir(parents=True)
    results = []
    mean_policy = None
    real = Real(args)
    try:
        for i in range(3):
            seed = args.seed + i
            predicted = forecasts[i]
            actual = flight(agent, real, goal, seed)
            real.conn.krpc.paused = True
            rows = [dict(type="start",profile=f"policy_{goal}"),dict(type="craft",vessel="Kerbal 1",
                    body="Kerbin",atmosphere_depth=70000), *real.trace,dict(type="end",outcome=actual["reached"])]
            with (folder/f"trial_{i}.jsonl").open("x") as f:
                for row in rows:
                    f.write(json.dumps(row)+"\n")
            errors = {k:abs(predicted[k]-actual[k])/max(abs(actual[k]),1e-6)
                      for k in ("seconds","peak_m","vertical_speed","horizontal_speed","liquid_fuel","solid_fuel")}
            passed = (actual["reached"] and predicted["reached"] and actual["stage"]==predicted["stage"]
                      and max(errors.values())<=.1)
            results.append(dict(sim=predicted,ksp=actual,error_fraction=errors,passed=passed,
                                horizontal_error_mps=abs(predicted["horizontal_speed"]-actual["horizontal_speed"])))
        if not all(result["passed"] for result in results):
            mean_policy = {
                "sim": flight(agent, sim, goal, seed=None),
                "ksp": flight(agent, real, goal, seed=None),
            }
            print(f"{goal} m mean policy: sim peak={mean_policy['sim']['peak_m']:.0f} m, "
                  f"KSP peak={mean_policy['ksp']['peak_m']:.0f} m", flush=True)
    finally:
        real.close()
    (folder/"comparison.json").write_text(
        json.dumps(dict(update=update,trials=results,mean_policy=mean_policy),indent=2))
    passed = all(r["passed"] for r in results)
    candidate = model if passed else tune(folder,model)
    print(f"{goal} m paired check: passed={passed}, details={folder}",flush=True)
    return passed,candidate


def train_ascent(args):
    if min(args.updates, args.rollout_steps, args.epochs, args.batch_size) < 1:
        raise ValueError("Updates, rollout steps, epochs and batch size must be positive.")
    if args.real_ascent and not args.resume:
        raise ValueError("--real-ascent requires --resume with an ascent checkpoint.")
    if args.wandb_run_id and not (args.wandb and args.resume):
        raise ValueError("--wandb-run-id requires --wandb and --resume.")
    path = Path("models") / args.checkpoint
    args.out = path.parent / path.stem
    args.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    count = 1 if args.real_ascent else args.sim_workers
    agent = PPOAgent(len(NAMES),action_size=5,device=args.device,learning_rate=args.learning_rate)
    update = steps = level = 0
    wandb_metadata = {}
    if args.resume:
        ck = torch.load(path,map_location=args.device,weights_only=True)
        if ck["contract"]!="ascent_manual_v1":
            raise ValueError("Incompatible ascent policy")
        model = ck["dynamics"]
        wandb_metadata = dict(ck.get("wandb") or {})
        agent.load_state_dict(ck["model"])
        agent.optimizer.load_state_dict(ck["optimizer"])
        update,steps,level = ck["update"],ck["steps"],ck["level"]
        torch.manual_seed(args.seed+update)
    else:
        model=manual_model(args.calibration)
    env = Real(args) if args.real_ascent else Batch(count,model)
    run = None
    try:
        if args.wandb:
            import wandb
            if args.wandb_run_id and wandb_metadata.get("id") not in (None, args.wandb_run_id):
                raise ValueError("--wandb-run-id differs from the checkpoint.")
            run_id = wandb_metadata.get("id") or args.wandb_run_id
            run = wandb.init(project=wandb_metadata.get("project") or args.wandb_project,
                             entity=wandb_metadata.get("entity") or args.wandb_entity,
                             name=args.wandb_name, mode=args.wandb_mode, id=run_id,
                             resume="allow" if run_id and args.wandb_mode=="online" else None)
            wandb_metadata = dict(id=run.id, project=run.project, entity=run.entity)
            run.define_metric("train/environment_steps")
            run.define_metric("*", step_metric="train/environment_steps")
        obs = env.reset(np.ones(count,bool))
        next_check=update+1
        for _ in range(args.updates):
            start = time.perf_counter()
            history = []
            peak = 0
            finished = successes = 0
            for t in range(args.rollout_steps):
                action,state,raw,logp,value = sample(agent, obs)
                obs,reward,term,trunc = env.step(action)
                peak = max(peak,float(env.raw()[:, 0].max()))
                with torch.no_grad():
                    bootstrap = agent.critic(agent.tensor(obs)).squeeze(-1)
                done = term|trunc
                finished += int(done.sum())
                successes += int((term & (env.high >= LEVELS[-1])).sum())
                history.append((state,raw,logp,value,agent.tensor(reward),bootstrap,
                                agent.tensor(~term),agent.tensor(~done)))
                if done.any():
                    obs = env.reset(done)
            if args.real_ascent:
                env.conn.krpc.paused = True
            states,actions,logps,values,rewards,boots,continuing,carry = map(torch.stack,zip(*history))
            history.clear()
            advantages = torch.empty_like(values)
            tail = 0
            for t in reversed(range(args.rollout_steps)):
                delta = rewards[t] + args.gamma*boots[t]*continuing[t]-values[t]
                tail = delta + args.gamma*args.gae_lambda*carry[t]*tail
                advantages[t] = tail
            collection = time.perf_counter()-start
            metrics = agent.update(states.flatten(0,1), actions.flatten(0,1), logps.flatten(),
                         advantages.flatten(), (values+advantages).flatten(), epochs=args.epochs,batch_size=args.batch_size)
            if args.real_ascent:
                env.conn.krpc.paused = False
            update += 1
            steps += count*args.rollout_steps
            save_ascent(path,agent,update,steps,level,model,wandb_metadata)
            if run is not None:
                log = {"train/environment_steps": steps, "train/update": update,
                       "rollout/collection_seconds": collection, "rollout/peak_m": peak,
                       "rollout/reward_mean": rewards.mean().item(),
                       "rollout/transitions_per_second": count*args.rollout_steps/collection,
                       "episode/finished": finished,
                       **{f"ppo/{k}":v for k,v in metrics.items() if v is not None}}
                if finished:
                    log["episode/success_rate"] = successes/finished
                run.log(log)
            print(f"update={update} steps={steps} collection/s={count*args.rollout_steps/collection:.0f} total/s={count*args.rollout_steps/(time.perf_counter()-start):.0f} peak={peak:.0f} m",flush=True)
            del states, actions, logps, values, rewards, boots, continuing, carry, advantages
            if (args.ksp_checks and not args.real_ascent and level < len(LEVELS)
                    and peak >= LEVELS[level] and update >= next_check):
                goal = LEVELS[level]
                save_ascent(args.out/f"milestone_{goal}.pt",agent,update,steps,level,model,wandb_metadata)
                next_check=update+10
                try:
                    passed,candidate = check(agent,args,goal,update,model)
                except (ConnectionError, TimeoutError) as error:
                    print(f"KSP check deferred: {error}",flush=True)
                    continue
                if candidate != model:
                    model=candidate
                    env = Batch(count,model)
                    obs = env.reset(np.ones(count,bool))
                if run is not None:
                    run.log({"train/environment_steps": steps, "milestone/target_m": goal,
                             "milestone/passed": int(passed)})
                if passed:
                    level += 1
                save_ascent(path,agent,update,steps,level,model,wandb_metadata)
    finally:
        if args.real_ascent:
            env.close()
        if run is not None:
            run.finish()


