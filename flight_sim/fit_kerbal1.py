"""Fit craft parameters from one prograde flight. Keep other profiles for validation."""
import argparse
import json
from pathlib import Path
import numpy as np

def fit(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    craft = next(r for r in rows if r["type"] == "craft")
    samples = [r for r in rows if r["type"] == "sample"]
    if rows[0]["profile"] != "prograde":
        raise ValueError("Use a prograde flight for calibration.")
    pad = samples[0]["telemetry"]
    params = {k: craft[k] for k in ("mu", "radius", "rotation_period", "atmosphere_depth")}
    params.update(pad_altitude=pad["altitude"], core=samples[0]["core_liquid_fuel"],
                  upper=pad["liquid_fuel"]-samples[0]["core_liquid_fuel"], solid=pad["solid_fuel"],
                  mixture=pad["oxidizer"]/pad["liquid_fuel"], density=craft["resource_kg_per_unit"])
    def group(stage):
        return [r for r in samples if r["telemetry"]["stage"] == stage]
    dry, engines, drag = {}, {}, {}
    for stage in (6,5,4,3,2,1,0):
        ts = [r["telemetry"] for r in group(stage)]
        dry[stage] = float(np.median([t["mass"] - sum(params["density"][name]*t[key] for name,key in
            (("SolidFuel","solid_fuel"),("LiquidFuel","liquid_fuel"),("Oxidizer","oxidizer"))) for t in ts]))
        if stage in (5,4,2):
            rs = [r for r in group(stage) if all(e["thrust"]>10 for e in r["tracked_engines"])
                  and r["telemetry"]["throttle"] > .99][4:-4]
            ts_burn = [r["telemetry"] for r in rs]
            pressure = [t["static_pressure"]/101325 for t in ts_burn]
            slope, intercept = np.polyfit(pressure,[sum(e["thrust"] for e in r["tracked_engines"]) for r in rs],1)
            key = "solid_fuel" if stage == 5 else "liquid_fuel"
            rate = -np.polyfit([t["ut"]-ts_burn[0]["ut"] for t in ts_burn],[t[key] for t in ts_burn],1)[0]
            engines[stage] = [intercept,slope,rate]
        if stage in (5,4,2,1):
            pts = [(t["mach"],np.linalg.norm(t["drag"])/t["dynamic_pressure"]) for t in ts if t["dynamic_pressure"]>10]
            drag[stage] = bins(pts,.12)
    params.update(dry=dry,engines=engines,drag=drag)
    ts = [r["telemetry"] for r in samples]
    params["atmos"] = bins([(t["altitude"],t["static_pressure"],t["atmosphere_density"],t["speed_of_sound"])
                           for t in ts if t["atmosphere_density"]>0],1000)
    parachute = {}
    for r in rows:
        if r["type"]=="sample":
            t=r["telemetry"]
        elif r["type"]=="recovery" and t["dynamic_pressure"]>1:
            parachute.setdefault(r["parachutes"][0],[]).append(np.linalg.norm(t["drag"])/t["dynamic_pressure"])
    params["canopy"] = [float(np.median(parachute[k])) for k in ("semi_deployed","deployed")]
    return params

def bins(points,width):
    a=np.asarray(points)
    labels=np.floor(a[:,0]/width)
    return [np.median(a[labels==k],axis=0).tolist() for k in np.unique(labels)]

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prograde")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(fit(args.prograde),indent=2),encoding="utf-8")
