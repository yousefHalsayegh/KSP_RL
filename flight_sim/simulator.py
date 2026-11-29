"""Batched equatorial Kerbal 1 simulator. SI units, pitch in degrees above east."""
import json
import math
from pathlib import Path
import numpy as np

class KerbalSim:
    def __init__(self, count=1, params=None, ground=0.0):
        self.p = p = params or json.loads(Path(__file__).with_name("kerbal1.json").read_text())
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
        self.done = np.zeros(count,dtype=bool)
        self.ground = ground
        self.canopy = np.zeros(count)  # effective canopy drag area
        self.t = 0.

    @property
    def mass(self):
        p=self.p
        return (self.dry[self.stage]+self.solid*p["density"]["SolidFuel"]+
                (self.core+self.upper)*(p["density"]["LiquidFuel"]+p["mixture"]*p["density"]["Oxidizer"]))

    def activate(self, pulse=True):
        """One stage per rising command; caller supplies a one-shot mask."""
        self.stage -= ((self.stage>0) & ~self.done & np.asarray(pulse,dtype=bool))
        self.solid[self.stage<5]=0
        self.core[self.stage<4]=0
        self.upper[self.stage<2]=0

    def step(self, throttle, pitch_deg, dt=.2, stage=False):
        """Advance all slots. Inputs broadcast; pitch is a target, not joystick deflection."""
        if not np.isfinite(dt) or dt<=0:
            raise ValueError("dt must be finite and positive")
        self.activate(stage)
        throttle=np.clip(throttle,0,1)
        n=max(1,math.ceil(dt/.1))
        for _ in range(n):
            self._advance(throttle,pitch_deg,dt/n)
        self.t+=dt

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
        mach=speed/sound
        mass=self.mass
        self.thrust.fill(0)
        for key,fuel,enabled,control in (
                ("5",self.solid,self.stage==5,1.),("4",self.core,(self.stage==4)|(self.stage==5),throttle),
                ("2",self.upper,self.stage==2,throttle)):
            vac,slope,rate=p["engines"][key]
            burn=np.minimum(fuel,rate*dt*control*enabled*~self.done)
            self.thrust+=np.maximum(0,vac+slope*pressure/101325)*burn/(rate*dt)
            fuel-=burn
        delta=(np.asarray(target)-self.pitch+180)%360-180
        self.pitch+=np.clip(delta/1.5,-25,25)*dt*~self.done
        angle=np.deg2rad(self.pitch)
        area=np.zeros_like(r)
        for k,curve in self.drag.items():
            select=(self.stage==k)
            if k==2: select |= self.stage==3
            if k==1: select |= self.stage==0
            area+=select*np.interp(mach,*curve)
        # Stock chute staging in the replay occurs only when the collector allows it.
        armed=(self.stage==0)&(self.radial<0)&(pressure>4000)
        canopy_target=np.where(self.h-self.ground<1000,p["canopy"][1],p["canopy"][0])
        self.canopy+=np.where(armed,(canopy_target-self.canopy)*(1-np.exp(-dt/1.5)),0)
        area=np.maximum(area,self.canopy)
        damping=1+dt*.5*rho*area*speed/mass
        active=(self.stage<6)&~self.done
        vr=(self.radial+dt*(self.thrust*np.sin(angle)/mass-p["mu"]/r**2+self.east**2/r))/damping
        ve=(v_e+dt*(self.thrust*np.cos(angle)/mass-self.radial*(self.east/r+self.omega)))/damping
        self.h+=np.where(active,dt*(self.radial+vr)/2,0)
        self.done|=active&(self.h<=self.ground)&(vr<0)
        self.h=np.maximum(self.h,self.ground)
        self.radial=np.where(active&~self.done,vr,0)
        self.east=np.where(active&~self.done,ve,0)+self.omega*(p["radius"]+self.h)

    def apsides(self):
        r=self.h+self.p["radius"]
        energy=(self.radial**2+self.east**2)/2-self.p["mu"]/r
        h2=(r*self.east)**2
        ecc=np.sqrt(np.maximum(0,1+2*energy*h2/self.p["mu"]**2))
        rp=h2/(self.p["mu"]*(1+ecc))
        ra=np.where(energy<0,-self.p["mu"]/np.minimum(energy,-1e-12)-rp,np.inf)
        return ra-self.p["radius"],rp-self.p["radius"]
