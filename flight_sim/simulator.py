"""Batched equatorial Kerbal 1 simulator. SI units, pitch in degrees above east."""
import json
import math
from pathlib import Path
import numpy as np

if __package__:
    from .manual_response import advance_rotation, body_rate, fit_and_check, flow_torque, predict_rate, rotate
else:
    from manual_response import advance_rotation, body_rate, fit_and_check, flow_torque, predict_rate, rotate

_checked_calibrations = False
BASE_PARAMETERS = Path(__file__).with_name("kerbal1.json")

class KerbalSim:
    def __init__(self, count=1, params=None, ground=0.0):
        global _checked_calibrations
        if params is None:
            if not _checked_calibrations:
                if __package__:
                    from .auto_calibrate import refresh
                else:
                    from auto_calibrate import refresh
                refresh(Path(__file__).resolve().parent.parent/"runs"/"calibration")
                _checked_calibrations = True
            params = parameters()
        self.p = p = params
        self.stack_lift_area = p.get("stack_lift_area", 0.)
        self.atmos = np.asarray(p["atmos"]).T
        self.drag = {int(k):np.asarray(v).T for k,v in p["drag"].items()}
        self.omega = 2*math.pi/p["rotation_period"]
        self.dry = np.array([p["dry"][str(i)] for i in range(7)])
        self.stage = np.full(count,6)
        self.h = np.full(count,p["pad_altitude"])
        self.core = np.full(count,float(p["core"]))
        self.upper = np.full(count,float(p["upper"]))
        self.solid = np.full(count,float(p["solid"]))
        self.radial = np.zeros(count)
        self.east = self.omega*(p["radius"]+self.h)
        self.pitch = np.full(count,90.)
        self.thrust = np.zeros(count)
        self.engine_thrust = np.zeros((count, 3))
        self.stage_aero = {int(stage): values for stage, values in p.get("stage_aero", {}).items()}
        self.gimbal = np.asarray(p["core_gimbal"]) if "core_gimbal" in p else None
        self.gimbal_direction = None
        self.record_forces = False
        self.thrust_vector = np.zeros((count, 3))
        self.aero_vector = np.zeros((count, 3))
        self.done = np.zeros(count,dtype=bool)
        self.ground = ground
        self.canopy = np.zeros(count)  # effective canopy drag area
        # Effective planar authority fitted by replaying the original apoapsis ascent.
        self.upper_authority_pa = p.get("upper_authority_pa", 1475.0)
        # Incremental drag area (m²) per unit of sin(incidence) beyond 0.02.
        self.upper_drag_gain = p.get("upper_drag_gain", 17.03)
        self.t = 0.
        self.manual_direction = None
        self.north = np.zeros(count)

    @property
    def mass(self):
        p=self.p
        return (self.dry[self.stage]+self.solid*p["density"]["SolidFuel"]+
                (self.core+self.upper)*(p["density"]["LiquidFuel"]+p["mixture"]*p["density"]["Oxidizer"]))

    def activate(self, pulse=True):
        """One stage per rising command; caller supplies a one-shot mask."""
        activated = (self.stage > 0) & ~self.done & np.asarray(pulse, dtype=bool)
        # Record remaining fuel before staging clears the detached tanks.
        liquid_mass_per_unit = (self.p["density"]["LiquidFuel"]
                                + self.p["mixture"] * self.p["density"]["Oxidizer"])
        discarded = np.where(activated & (self.stage == 5),
                             self.solid * self.p["density"]["SolidFuel"], 0.0)
        discarded += np.where(activated & (self.stage == 4), self.core * liquid_mass_per_unit, 0.0)
        discarded += np.where(activated & (self.stage == 2), self.upper * liquid_mass_per_unit, 0.0)
        self.stage -= activated
        self.solid[self.stage<5]=0
        self.core[self.stage<4]=0
        self.upper[self.stage<2]=0
        return discarded

    def step(self, throttle, pitch_deg, dt=.2, stage=False):
        """Advance all slots. Inputs broadcast; pitch is a target, not joystick deflection."""
        if not np.isfinite(dt) or dt<=0:
            raise ValueError("dt must be finite and positive")
        discarded_propellant_mass = self.activate(stage)
        throttle=np.clip(throttle,0,1)
        n=max(1,math.ceil(dt/.1 - 1e-8))
        for _ in range(n):
            self._advance(throttle,pitch_deg,dt/n)
        self.t+=dt
        return discarded_propellant_mass

    def _advance(self,throttle,target,dt):
        p=self.p
        r=p["radius"]+self.h
        pressure,rho,sound=[np.interp(self.h,self.atmos[0],col) for col in self.atmos[1:]]
        # Taper the last measured layer to the atmosphere boundary.
        taper=np.clip((p["atmosphere_depth"]-self.h)/(p["atmosphere_depth"]-self.atmos[0,-1]),0,1)
        pressure*=taper
        rho*=taper
        v_e=self.east-self.omega*r
        speed=np.hypot(self.radial,v_e)
        manual = self.manual_direction is not None
        if manual:
            speed=np.hypot(speed,self.north)
        mach=speed/sound
        mass=self.mass
        self.thrust.fill(0)
        for index, (key,fuel,enabled,control) in enumerate((
                ("5",self.solid,self.stage==5,1.),("4",self.core,(self.stage==4)|(self.stage==5),throttle),
                ("2",self.upper,self.stage==2,throttle))):
            vac,slope,rate=p["engines"][key]
            burn=np.minimum(fuel,rate*dt*control*enabled*~self.done)
            self.engine_thrust[:, index] = np.maximum(0,vac+slope*pressure/101325)*burn/(rate*dt)
            self.thrust += self.engine_thrust[:, index]
            fuel-=burn
        # Kerbal 1 upper stack: dynamic pressure limits achievable incidence.
        flight_path=np.rad2deg(np.arctan2(self.radial,v_e))
        q=0.5*rho*speed**2
        margin=np.rad2deg(np.arcsin(np.clip(self.upper_authority_pa/np.maximum(q,1.),0,1)))
        incidence=(np.asarray(target)-flight_path+180)%360-180
        limited=flight_path+np.clip(incidence,-margin,margin)
        constrained=(self.stage==2)&(q>self.upper_authority_pa)
        target=np.where(constrained,limited,target)
        delta=(target-self.pitch+180)%360-180
        self.pitch+=np.clip(delta/1.5,-25,25)*dt*~self.done
        angle=np.deg2rad(self.pitch)
        up_force, east_force = np.sin(angle), np.cos(angle)
        if manual:
            up_force,north_force,east_force=self.manual_direction.T
            self.pitch=np.degrees(np.arcsin(np.clip(up_force,-1,1)))
        area=np.zeros_like(r)
        for k,curve in self.drag.items():
            select=(self.stage==k)
            if k==2: select |= self.stage==3
            if k==1: select |= self.stage==0
            area+=select*np.interp(mach,*curve)
        upper_incidence=np.deg2rad(self.pitch-flight_path)
        if manual:
            airflow = np.column_stack((self.radial, self.north, v_e)) / np.maximum(speed[:, None], 1e-9)
            cosine = np.clip(np.sum(self.manual_direction * airflow, axis=1), -1., 1.)
            upper_incidence=np.arccos(cosine)
        area+=(self.stage==2)*self.upper_drag_gain*np.maximum(0,np.abs(np.sin(upper_incidence))-0.02)
        lift_area = np.full_like(r, self.stack_lift_area)
        if manual:
            for stage, coefficients in self.stage_aero.items():
                active_stage = self.stage == stage
                reference_area = np.interp(mach, *np.asarray(coefficients["mach_area"]).T)
                area = np.where(active_stage, reference_area + coefficients["incidence_area"] *
                                np.sin(upper_incidence)**2, area)
                lift_area = np.where(active_stage, coefficients["lift_area"], lift_area)
        # Stock chute staging in the replay occurs only when the collector allows it.
        armed=(self.stage==0)&(self.radial<0)&(pressure>4000)
        canopy_target=np.where(self.h-self.ground<1000,p["canopy"][1],p["canopy"][0])
        self.canopy+=np.where(armed,(canopy_target-self.canopy)*(1-np.exp(-dt/1.5)),0)
        area=np.maximum(area,self.canopy)
        damping=1+dt*.5*rho*area*speed/mass
        active=(self.stage<6)&~self.done
        lift_scale = (self.stage >= 4) * q * lift_area / mass
        if manual:
            # Keep the fitted sin(2*incidence) magnitude and apply it in the
            # plane through the nose and airflow, perpendicular to airflow.
            normal = self.manual_direction - cosine[:, None] * airflow
            lift_up, lift_north, lift_east = ((2 * lift_scale * cosine)[:, None] * normal).T
            thrust_up, thrust_north, thrust_east = (self.thrust[:, None] * self.manual_direction).T
            if self.gimbal_direction is not None:
                correction = self.engine_thrust[:, 1, None] * (self.gimbal_direction - self.manual_direction)
                thrust_up += correction[:, 0]
                thrust_north += correction[:, 1]
                thrust_east += correction[:, 2]
        else:
            lift_accel = lift_scale * np.sin(2 * upper_incidence)
            gamma = np.deg2rad(flight_path)
            lift_up, lift_east = lift_accel * np.cos(gamma), -lift_accel * np.sin(gamma)
            thrust_up, thrust_east = self.thrust * up_force, self.thrust * east_force
        vr=(self.radial+dt*(thrust_up/mass+lift_up-p["mu"]/r**2+self.east**2/r))/damping
        ve=(v_e+dt*(thrust_east/mass+lift_east-self.radial*(self.east/r+self.omega)))/damping
        if manual:
            vr+=dt*self.north**2/r/damping
            vn=(self.north+dt*(thrust_north/mass+lift_north-self.radial*self.north/r))/damping
            if self.record_forces:
                self.thrust_vector[:] = np.column_stack((thrust_up, thrust_north, thrust_east))
                implicit_drag = -.5 * rho * area * speed
                self.aero_vector[:] = (mass[:, None] * np.column_stack((lift_up, lift_north, lift_east))
                                       + implicit_drag[:, None] * np.column_stack((vr, vn, ve)))
        self.h+=np.where(active,dt*(self.radial+vr)/2,0)
        self.done|=active&(self.h<=self.ground)&(vr<0)
        self.h=np.maximum(self.h,self.ground)
        self.radial=np.where(active&~self.done,vr,0)
        if manual:
            self.north=np.where(active & ~self.done,vn,0)
        self.east=np.where(active&~self.done,ve,0)+self.omega*(p["radius"]+self.h)

    def flight_observation(self):
        """KSP telemetry fields available from the batched physics state."""
        radius = self.p["radius"] + self.h
        horizontal_speed = np.hypot(self.east - self.omega * radius, self.north)
        surface_speed = np.hypot(self.radial, horizontal_speed)
        apoapsis, periapsis, eccentricity = self.orbital_elements()
        return {
            "altitude": self.h.copy(),
            "surface_altitude": self.h - self.ground,
            "vertical_speed": self.radial.copy(),
            "horizontal_speed": horizontal_speed,
            "surface_speed": surface_speed,
            "dynamic_pressure": self.dynamic_pressure(surface_speed),
            "apoapsis": apoapsis,
            "periapsis": periapsis,
            "eccentricity": eccentricity,
            "mass": self.mass,
            "thrust": self.thrust.copy(),
            "liquid_fuel": self.core + self.upper,
            "oxidizer": (self.core + self.upper) * self.p["mixture"],
            "solid_fuel": self.solid.copy(),
            "stage": self.stage.copy(),
            "parachute_deployed": (self.stage == 0) & (self.canopy > 0.0),
        }

    def surface_velocity(self):
        east = self.east - self.omega * (self.p["radius"] + self.h)
        return np.column_stack((self.radial, self.north, east))

    def set_steering(self, attitude, controls):
        self.manual_direction = attitude.axes()[0]
        if self.gimbal is not None:
            transverse = controls @ self.gimbal[:3] + self.gimbal[3]
            direction = unit(np.column_stack((transverse[:, 0], np.ones(len(controls)), transverse[:, 1])))
            self.gimbal_direction = rotate(attitude.q, direction) @ attitude.frame.T

    def dynamic_pressure(self, speed):
        density = np.interp(self.h, self.atmos[0], self.atmos[2])
        depth = self.p["atmosphere_depth"]
        density *= np.clip((depth - self.h) / (depth - self.atmos[0, -1]), 0, 1)
        return 0.5 * density * speed**2

    def orbital_elements(self):
        radius = self.h + self.p["radius"]
        mu = self.p["mu"]
        tangent_speed_squared = self.east**2 + self.north**2
        energy = (self.radial**2 + tangent_speed_squared) / 2 - mu / radius
        angular_momentum_squared = radius**2 * tangent_speed_squared
        eccentricity = np.sqrt(np.maximum(0, 1 + 2 * energy * angular_momentum_squared / mu**2))
        periapsis = angular_momentum_squared / (mu * (1 + eccentricity))
        with np.errstate(divide="ignore"):
            apoapsis = np.where(energy < 0, -mu / energy - periapsis, np.inf)
        return apoapsis-self.p["radius"], periapsis-self.p["radius"], eccentricity

    def apsides(self):
        apoapsis, periapsis, _ = self.orbital_elements()
        return apoapsis, periapsis


def unit(x):
    return x / np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)


def surface(sample):
    up = unit(np.asarray(sample["position"]))
    # The pad's inertial velocity supplies east. In flight the spin axis
    # measured at the pad supplies north, independently of vessel velocity.
    east = unit(np.cross(up,np.cross(sample["velocity"],up)))
    north = unit(np.cross(east,up))
    return np.stack((up,north,east))


def manual_model(root):
    pairs = sorted((p for p in root.rglob("pulse_repeat.jsonl") if p.with_name("pulse_fit.jsonl").exists()),
                   key=lambda p:p.stat().st_mtime)
    if not pairs:
        raise FileNotFoundError(f"Need pulse_fit.jsonl and pulse_repeat.jsonl from Kerbal 1 under {root}")
    repeat = pairs[-1]
    fit = repeat.with_name("pulse_fit.jsonl")
    model,_,_ = fit_and_check(fit,repeat)
    with fit.open() as f:
        pad = next(r["telemetry"] for line in f if (r:=json.loads(line))["type"]=="sample")
    if pad["stage"]!=6:
        raise ValueError("Pulse flight must start on the intact launchpad stack")
    model.update(pad_rotation=unit(np.asarray(pad["rotation"])).tolist(), frame=surface(pad).tolist(),
                 rate_scale=1., source=str(fit))
    return model


class Attitude:
    def __init__(self,count,model):
        self.model=model
        self.frame=np.asarray(model["frame"])
        self.q=np.tile(model["pad_rotation"],(count,1))
        self.rate=np.zeros((count,3))

    def axes(self):
        forward=rotate(self.q,np.array([0.,1.,0.])) @ self.frame.T
        right=rotate(self.q,np.array([1.,0.,0.])) @ self.frame.T
        return forward,right

    def advance(self,controls,active,dt,velocity=None,pressure=None,throttle=None):
        flow = None
        if velocity is not None and "aero_gain" in self.model:
            flow = flow_torque(self.q, velocity @ self.frame, pressure)
        w=predict_rate(self.model,self.rate,controls,dt,flow,throttle,pressure)
        w*=active[:,None]
        mean=(self.rate+w)*.5*self.model["rate_scale"]
        self.q=advance_rotation(self.q,mean,dt)
        self.rate=w


def real_axes(sample,north):
    up=unit(np.asarray(sample["position"]))
    east=unit(np.cross(up,north))
    frame=np.stack((up,unit(np.cross(east,up)),east))
    q=unit(np.asarray(sample["rotation"]))
    return rotate(q,np.array([0.,1.,0.]))@frame.T,rotate(q,np.array([1.,0.,0.]))@frame.T,body_rate(sample)


LEVELS = (5000, 20000, 40000, 70000)
DT = 0.2
LIMIT = 600
FIELDS = ("altitude", "vertical_speed", "horizontal_speed", "pitch", "liquid_fuel", "solid_fuel", "stage")
AXES = tuple(f"{vector}_{axis}" for vector in ("forward","right","rate") for axis in range(3))
NAMES = (*FIELDS, *AXES, "stage_button", "stage_cooldown", "elapsed")
SCALES = np.array([70000, 1000, 1000, 90, 585, 750, 6, *([1.]*9)], dtype=np.float32)


def parameters():
    with BASE_PARAMETERS.open(encoding="utf-8") as stream:
        base = json.load(stream)
    path = BASE_PARAMETERS.with_name("kerbal1_active.json")
    active = json.loads(path.read_text(encoding="utf-8")) if path.exists() else base
    return {**active, **base.get("physics_calibration", {})}


def load_steering_models():
    """Read the reusable steering baseline independently of physics overrides."""
    with BASE_PARAMETERS.open(encoding="utf-8") as stream:
        return json.load(stream).get("steering_models", {})


class Task:
    def __init__(self, count):
        self.button = np.zeros(count, bool)
        self.ready_at = np.zeros(count)
        self.age = np.zeros(count)
        self.high = np.zeros(count)

    def reset_task(self, mask, heights):
        self.button[mask] = False
        self.ready_at[mask] = self.age[mask] = 0
        self.high[mask] = heights

    def controls(self, actions):
        button = actions[:, 4] > 0.5
        fire = button & ~self.button & (self.age >= self.ready_at)
        self.ready_at[fire] = self.age[fire] + 2
        self.button[:] = button
        return (actions[:, 0]+1)/2, actions[:, 1:4], fire

    def encode(self, raw):
        cooldown = np.maximum(0, self.ready_at-self.age)/2
        return np.column_stack((raw/SCALES, self.button, cooldown, self.age/LIMIT)).astype(np.float32)

    def finish(self, raw, dt, crashed):
        self.age += dt
        altitude = raw[:, 0]
        gain = np.maximum(0, np.minimum(altitude, LEVELS[-1])-self.high)
        self.high = np.maximum(self.high, altitude)
        success = altitude >= LEVELS[-1]
        term = success | crashed
        trunc = ~term & ((self.age >= LIMIT) | ((raw[:, 6] == 6) & (self.age >= 15)))
        reward = gain/1000 - .001*dt + 10*success - 2*crashed
        return self.encode(raw), reward, term, trunc


class Batch(Task):
    def __init__(self, count, model, params=None):
        super().__init__(count)
        p = parameters() if params is None else params
        self.attitude = Attitude(count,model)
        self.sim = KerbalSim(count, params=p, ground=p["pad_altitude"])
        self.reset(np.ones(count, bool))

    def raw(self):
        s = self.sim
        speed = np.hypot(s.north,s.east-s.omega*(s.p["radius"]+s.h))
        return np.column_stack((s.h,s.radial,speed,s.pitch,s.core+s.upper,s.solid,s.stage,*self.attitude.axes(),self.attitude.rate))

    def reset(self, mask):
        s = self.sim
        self.attitude.q[mask]=self.attitude.model["pad_rotation"]
        self.attitude.rate[mask]=0
        s.north[mask]=0
        s.stage[mask] = 6
        s.h[mask] = s.p["pad_altitude"]
        s.east[mask] = s.omega*(s.p["radius"]+s.h[mask])
        s.pitch[mask] = 90
        s.core[mask], s.upper[mask], s.solid[mask] = s.p["core"], s.p["upper"], s.p["solid"]
        s.radial[mask] = s.thrust[mask] = s.canopy[mask] = 0
        s.done[mask] = False
        self.reset_task(mask, s.h[mask])
        return self.encode(self.raw())

    def step(self, actions):
        throttle, controls, fire = self.controls(actions)
        self.sim.activate(fire)
        for _ in range(2):
            self.attitude.advance(controls,self.sim.stage<6,DT/2)
            self.sim.manual_direction=self.attitude.axes()[0]
            self.sim.step(throttle, self.sim.pitch, DT/2)
        return self.finish(self.raw(), DT, self.sim.done)
