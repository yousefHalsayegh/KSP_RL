"""Signed body angular-rate response to manual [pitch, yaw, roll] inputs."""
import json
from pathlib import Path
import numpy as np

def body_rate(sample):
    q=np.asarray(sample["rotation"],float)
    q=q/np.linalg.norm(q)
    v=np.asarray(sample["angular_velocity"],float)
    # Inverse of the vessel-to-inertial rotation (quaternion in x,y,z,w order).
    u=-q[:3]
    return v+2*np.cross(u,np.cross(u,v)+q[3]*v)

def read_window(path):
    with path.open() as f:
        rows=[json.loads(line) for line in f if line.strip()]
    if rows[-1]["type"]!="end":
        raise ValueError(f"Incomplete flight: {path}")
    commands=[r for r in rows if r["type"]=="command" and r.get("mode")=="manual_pulse"]
    if not commands:
        raise ValueError(f"No manual controls: {path}")
    times=np.array([r["ut"] for r in commands])
    inputs=np.array([r["manual_inputs"] for r in commands])
    samples=[r["telemetry"] for r in rows if r["type"]=="sample" and times[0]<=r["telemetry"]["ut"]<=times[-1]]
    t=np.array([s["ut"] for s in samples])
    if len(t)<8 or np.any(np.diff(t)<=0) or any(s["stage"]!=5 for s in samples):
        raise ValueError("Need one continuous stage-5 pulse window")
    # Split at actual command times; interpolate rates only for the fitting targets.
    grid=np.unique(np.r_[t,times[(times>t[0])&(times<t[-1])]])
    w=np.array([body_rate(s) for s in samples])
    rates=np.column_stack([np.interp(grid,t,v) for v in w.T])
    control=inputs[np.searchsorted(times,grid[:-1],side="right")-1]
    if np.linalg.matrix_rank(control)<3:
        raise ValueError("Missing an independent excitation on one or more axes")
    return np.diff(grid),control,rates

def predict_rate(model,rate,control,dt):
    """Advance body-frame rad/s. Supports a batch of rates and controls."""
    damping=np.asarray(model["damping"])
    drive=np.einsum("...i,...ij->...j", control, model["gain"])+np.asarray(model["bias"])
    return np.exp(-damping*dt)*rate + (-np.expm1(-damping*dt)/damping)*drive

def fit_and_check(fit,repeat):
    dt,u,w=read_window(fit)
    # Fit constant torque per input plus diagonal damping and a local disturbance bias.
    gains=[]; damping=[]; bias=[]
    for axis in range(3):
        best=None
        for d in np.geomspace(.05,12,48):
            b=-np.expm1(-d*dt)/d
            x=np.column_stack([u,np.ones(len(dt))])*b[:,None]
            y=w[1:,axis]-np.exp(-d*dt)*w[:-1,axis]
            coef=np.linalg.lstsq(x,y,rcond=None)[0]
            loss=np.sum((x@coef-y)**2)
            if best is None or loss<best[0]:
                best=(loss,d,coef)
        damping.append(float(best[1])); gains.append(best[2][:3]); bias.append(float(best[2][3]))
    model=dict(damping=damping,gain=np.array(gains).T.tolist(),bias=bias)
    dt,u,w=read_window(repeat)
    pred=[w[0]]
    for step,action in zip(dt,u):
        pred.append(predict_rate(model,pred[-1],action,step))
    return model,w,np.array(pred)
