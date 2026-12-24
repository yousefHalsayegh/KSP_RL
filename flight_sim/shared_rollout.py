"""Batched Kerbal 1 physics using the live KSP environment's reward and encoder."""
from types import SimpleNamespace as NS

import numpy as np
import torch

from environment import KSPEnvironment
from .simulator import Attitude, KerbalSim, load_steering_models, parameters, rotate


class Propellant:
    def __init__(self, capacity):
        self.capacity = capacity
        self.quantities = capacity.copy()
        self.names = tuple(capacity)

    def max(self, name):
        return self.capacity[name]

    def amount(self, name):
        return self.quantities[name]


class SimClient:
    def __init__(self, params, initial):
        body = NS(atmosphere_depth=params["atmosphere_depth"], equatorial_radius=params["radius"],
                  gravitational_parameter=params["mu"])
        situations = ("pre_launch", "flying", "sub_orbital", "orbiting", "escaping", "landed", "splashed")
        self.sc = NS(ut=0., Resources=NS(density=params["density"].__getitem__),
                     VesselSituation=NS(**{name: name for name in situations}))
        self.vessel = NS(orbit=NS(body=body), parts=NS(all=[]))
        self.control = NS(current_stage=6)
        self.conn = NS(krpc=NS(ObjectDestroyedException=LookupError))
        self.before = self.after = initial
        self.destroyed = False
        self.stacks = {}
        for key, activation, separation in (("solid", 5, 4), ("core", 5, 3), ("upper", 2, 1)):
            fuel = params[key]
            resources = ({"SolidFuel": fuel} if key == "solid" else
                         {"LiquidFuel": fuel, "Oxidizer": fuel * params["mixture"]})
            self.stacks[key] = NS(stage=activation, decouple_stage=separation,
                                  resources=Propellant(resources), engine=NS(active=False, thrust=0., has_fuel=True))
        self.vessel.parts.all = list(self.stacks.values())

    def read_observation(self):
        return self.before

    def manual_control(self):
        pass

    def vessel_exists(self):
        return not self.destroyed

    def activate_next_stage(self):
        return self.control.current_stage - 1

    def step(self, **kwargs):
        self.sc.ut = self.after["ut"]
        self.control.current_stage = self.after["stage"]
        self.vessel.parts.all = [part for part in self.stacks.values() if part.decouple_stage < self.control.current_stage]
        for key, part in self.stacks.items():
            thrust, fuel = self.after["engines"][key]
            part.engine.active = thrust > 0
            part.engine.thrust = thrust
            part.engine.has_fuel = fuel > 1e-8
            if key == "solid":
                part.resources.quantities["SolidFuel"] = fuel
            else:
                part.resources.quantities["LiquidFuel"] = fuel
                part.resources.quantities["Oxidizer"] = fuel * self.after["mixture"]
        self.before = self.after
        return self.after


class SharedSim:
    def __init__(self, count, pad, models, goal, episode_seconds, *, control_dt=None):
        self.pad = pad
        self.goal = goal
        self.count = count
        if models is None:
            models = load_steering_models()
        p = parameters()
        stage5 = models.get("5", models.get(5))
        if stage5 is not None:
            p = {**p, **stage5.get("physics_calibration", {})}
        self.sim = KerbalSim(count, params=p, ground=p["pad_altitude"])
        if abs(float(self.sim.mass[0]) - pad["mass"]) > 2 or pad["stage"] != 6:
            raise ValueError("Hybrid simulation requires the calibrated Kerbal 1 pad craft.")
        up = np.asarray(pad["position"], dtype=float)
        up /= np.linalg.norm(up)
        east = np.asarray(pad["velocity"]) - np.dot(pad["velocity"], up) * up
        east /= np.linalg.norm(east)
        frame = [up.tolist(), np.cross(east, up).tolist(), east.tolist()]
        stage_models = [models.get(str(stage), models.get(stage, models.get("5", models.get(5))))
                        for stage in range(7)]
        if stage_models[5] is None:
            raise ValueError("SharedSim requires a stage-5 steering model from the checkpoint or kerbal1.json.")
        self.response = {
            name: np.asarray([model[name] for model in stage_models])
            for name in ("gain", "damping", "bias")
        }
        self.response["aero_gain"] = np.asarray([model.get("aero_gain", [0., 0., 0.])
                                                  for model in stage_models])
        if any("throttle_gain" in model for model in stage_models):
            self.response["throttle_gain"] = np.asarray([
                model.get("throttle_gain", np.zeros((3, 3))) for model in stage_models
            ])
        self.response["aero_rate_damping"] = np.asarray([
            model.get("aero_rate_damping", [0., 0., 0.]) for model in stage_models
        ])
        self.use_aero = bool(np.any(self.response["aero_gain"]) or np.any(self.response["aero_rate_damping"]))
        self.control_dt = float(stage_models[5].get("control_dt", .2) if control_dt is None else control_dt)
        if not np.isfinite(self.control_dt) or self.control_dt <= 0:
            raise ValueError("SharedSim control interval must be finite and positive.")
        self.calibration_versions = {
            stage: stage_models[stage].get("calibration_id", "legacy") for stage in (5, 4, 2)
        }
        print(f"[sim] steering models {self.calibration_versions} | control interval {self.control_dt:.3f}s"
              f" | physics {p.get('physics_calibration_id', 'legacy')}",
              flush=True)
        self.attitude = Attitude(count, {"pad_rotation": pad["rotation"], "frame": frame, "rate_scale": 1.})
        self.age = np.zeros(count)
        self.throttle = np.zeros(count)
        self.controls = np.zeros((count, 3))
        self.envs = []
        telemetry = self.observations(np.zeros((count, 3)))
        for i in range(count):
            client = SimClient(p, telemetry[i])
            env = KSPEnvironment(client, shared_ascent=True, episode_seconds=episode_seconds)
            env.ascent_goal = self.goal
            env.reset_from_observation(telemetry[i])
            self.envs.append(env)
        self.states = np.stack([env.last_state for env in self.envs])

    def observations(self, thrust):
        s = self.sim
        values = s.flight_observation()
        rates = rotate(self.attitude.q, self.attitude.rate)
        rows = []
        p = s.p
        pressure = np.interp(s.h, s.atmos[0], s.atmos[1])
        depth = p["atmosphere_depth"]
        pressure *= np.clip((depth-s.h)/(depth-s.atmos[0,-1]), 0, 1)
        stages = s.stage
        available = sum(np.maximum(0., vac + slope * pressure / 101325)
                        * (fuel > 1e-8) * active
                        for (vac,slope,_),fuel,active in (
                            (p["engines"]["5"],s.solid,stages==5),
                            (p["engines"]["4"],s.core,(stages==5)|(stages==4)),
                            (p["engines"]["2"],s.upper,stages==2)))
        for i in range(self.count):
            row = {name: array[i].item() for name, array in values.items()}
            stage = s.stage[i]
            row.update(ut=self.age[i], dt=self.control_dt, rotation=self.attitude.q[i].copy(), angular_velocity=rates[i],
                       available_thrust=available[i], throttle=self.throttle[i], pitch_input=self.controls[i,0],
                       yaw_input=self.controls[i,1], roll_input=self.controls[i,2],
                       electric_charge=self.pad["electric_charge"],
                       monopropellant=self.pad["monopropellant"] if stage >= 2 else self.pad["capsule_monopropellant"],
                       situation="pre_launch" if stage==6 else "flying", mixture=p["mixture"],
                       engines={key: (thrust[i,j], fuel[i]) for j,(key,fuel) in enumerate(
                           (("solid",s.solid),("core",s.core),("upper",s.upper)))})
            rows.append(row)
        return rows

    def step(self, actions):
        s = self.sim
        requested = actions[:,4] > .5
        fire = np.array([request and not e.stage_requested and e.staging_cooldown_remaining(e.client.sc.ut) <= 0
                         for e,request in zip(self.envs,requested)])
        s.activate(fire)
        self.throttle[:] = (actions[:,0]+1)/2
        self.controls[:] = actions[:,1:4]
        for name, values in self.response.items():
            self.attitude.model[name] = values[s.stage]
        substeps = max(1, int(np.ceil(self.control_dt / .1 - 1e-8)))
        dt = self.control_dt / substeps
        for _ in range(substeps):
            velocity = s.surface_velocity() if self.use_aero else None
            pressure = s.dynamic_pressure(np.linalg.norm(velocity, axis=-1)) if self.use_aero else None
            self.attitude.advance(self.controls, s.stage < 6, dt, velocity, pressure, self.throttle)
            s.set_steering(self.attitude, self.controls)
            s.step(self.throttle,s.pitch,dt)
        self.age += self.control_dt
        rows = self.observations(s.engine_thrust)
        transitions = []
        for i,(env,row,action) in enumerate(zip(self.envs,rows,actions)):
            env.client.after = row
            env.client.destroyed = bool(s.done[i])
            transitions.append(env.step(action))
        final, reward, terminated, truncated, infos = zip(*transitions)
        done = np.asarray(terminated) | np.asarray(truncated)
        final_states = np.stack(final)
        self.states = final_states.copy()
        if done.any():
            s.h[done] = s.p["pad_altitude"]
            s.stage[done] = 6
            s.east[done] = s.omega*(s.p["radius"]+s.h[done])
            s.radial[done] = s.north[done] = s.thrust[done] = s.canopy[done] = 0
            s.core[done],s.upper[done],s.solid[done] = s.p["core"],s.p["upper"],s.p["solid"]
            s.done[done] = False
            self.age[done] = self.throttle[done] = 0
            self.controls[done] = self.attitude.rate[done] = 0
            self.attitude.q[done] = self.pad["rotation"]
            reset_rows = self.observations(np.zeros((self.count,3)))
            for i in np.flatnonzero(done):
                self.envs[i].client = SimClient(s.p,reset_rows[i])
                self.states[i] = self.envs[i].reset_from_observation(reset_rows[i])
        return final_states, np.asarray(reward), np.asarray(terminated), np.asarray(truncated), infos

    @torch.no_grad()
    def collect(self, agent, steps):
        shape = (steps, self.count)
        rollout = {name: np.empty(shape,dtype=dtype) for name,dtype in
                   (("rewards","f"),("values","f"),("next_values","f"),("old_log_probabilities","f"),
                    ("terminated","?"),("truncated","?"))}
        rollout["states"] = np.empty((*shape,agent.observation_size),np.float32)
        rollout["raw_actions"] = np.empty((*shape,5),np.float32)
        successes = finished = 0
        sums = {}
        for t in range(steps):
            state = agent.tensor(self.states)
            dist = agent.distribution(state)
            action = dist.sample()
            rollout["states"][t] = self.states
            rollout["raw_actions"][t] = action.cpu().numpy()
            rollout["values"][t] = agent.critic(state).squeeze(-1).cpu().numpy()
            rollout["old_log_probabilities"][t] = agent.action_log_probability(dist,action).cpu().numpy()
            final,rewards,term,trunc,infos = self.step(action.tanh().cpu().numpy())
            rollout["rewards"][t],rollout["terminated"][t],rollout["truncated"][t] = rewards,term,trunc
            rollout["next_values"][t] = agent.critic(agent.tensor(final)).squeeze(-1).cpu().numpy()
            finished += int((term|trunc).sum())
            for info in infos:
                successes += int(info["end_reason"]=="ascent_goal")
                for name,value in info["reward_components"].items():
                    sums[name] = sums.get(name,0.) + value
        return rollout, successes, finished, {k:v/(steps*self.count) for k,v in sums.items()}
