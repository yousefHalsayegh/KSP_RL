"""Replay KSP command times; emit aligned predictions, observations and phase errors."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from simulator import KerbalSim

def replay(path,outdir,params=None):
    with path.open(encoding="utf-8") as f:
        rows=[json.loads(line) for line in f if line.strip()]
    samples=[r["telemetry"] for r in rows if r["type"]=="sample"]
    commands=[r for r in rows if r["type"]=="command"]
    if not samples or not commands:
        raise ValueError(f"{path}: missing samples or commands")
    sim=KerbalSim(params=params)
    craft=next(r for r in rows if r["type"]=="craft")
    if (craft["body"]!="Kerbin" or samples[0]["stage"]!=6 or
            abs(samples[0]["mass"]-sim.mass[0])>2):
        raise ValueError(f"{path}: calibration expects the Kerbal 1 pad configuration")
    # Align independent streams by game UT. At equal times observe before applying a command.
    clock=samples[0]["ut"]
    sim.h[:]=samples[0]["altitude"]
    pitch,throttle=90.,0.
    events=sorted([(s["ut"],0,s) for s in samples]+[(c["ut"],1,c) for c in commands],
                  key=lambda item:item[:2])
    errors={}
    peak=sim.h[0]
    with (outdir/(path.stem+"_comparison.csv")).open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["seconds","stage_ksp","stage_sim","alt_ksp","alt_sim","vertical_speed_ksp",
                         "vertical_speed_sim","mass_ksp","mass_sim","pitch_ksp","pitch_sim","thrust_ksp",
                         "thrust_sim","liquid_ksp","liquid_sim","solid_ksp","solid_sim","apoapsis_ksp","apoapsis_sim"])
        for ut,command,row in events:
            if ut>clock:
                sim.step(throttle,pitch,ut-clock)
                clock=ut
            if command:
                if row["stage_requested"]:
                    sim.activate()
                throttle=row["throttle"]
                direction=row["direction_surface"]
                if direction is not None:
                    # Surface axes up, north, east. Model projects the command onto the east/up plane.
                    pitch=math.degrees(math.atan2(direction[0],direction[2]))
                elif row["pitch_deg"] is not None:
                    pitch=row["pitch_deg"]
                continue
            height,vr,mass=sim.h[0],sim.radial[0],sim.mass[0]
            peak=max(peak,height)
            phase="powered_stack" if row["stage"]>=2 else "capsule"
            errors.setdefault(phase,[]).append((height-row["altitude"],vr-row["vertical_speed"],mass-row["mass"]))
            writer.writerow([ut-samples[0]["ut"],row["stage"],sim.stage[0],row["altitude"],height,
                             row["vertical_speed"],vr,row["mass"],mass,row["pitch"],sim.pitch[0],row["thrust"],
                             sim.thrust[0],row["liquid_fuel"],sim.core[0]+sim.upper[0],row["solid_fuel"],
                             sim.solid[0],row["apoapsis"],sim.apsides()[0][0]])
    peak_obs=max(s["altitude"] for s in samples)
    summary=[]
    for phase,values in errors.items():
        rmse=np.sqrt(np.mean(np.square(values),axis=0))
        summary.append([path.stem,phase,len(values),peak_obs,peak,*rmse])
    print(f"{path.stem:20} peak KSP/sim {peak_obs:9.1f}/{peak:9.1f} m   attached-stack altitude RMSE {summary[0][5]:8.1f} m")
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--out",type=Path,default=Path("sim_results"))
    parser.add_argument("--params",type=Path,help="Candidate parameters; defaults to kerbal1.json beside simulator.py")
    args=parser.parse_args()
    params=json.loads(args.params.read_text(encoding="utf-8")) if args.params else None
    names=("prograde","apoapsis","confirmed_staging","overstage","steering_failure","cruise")
    paths=[args.input] if args.input.is_file() else [args.input/(name+".jsonl") for name in names if (args.input/(name+".jsonl")).is_file()]
    if not paths: parser.error("Supply a collector JSONL or a timestamped directory containing flight files.")
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["profile","ksp_phase","samples","peak_actual_m","peak_predicted_m","altitude_rmse_m","vertical_speed_rmse_m_s","mass_rmse_kg"])
        for path in paths: w.writerows(replay(path,args.out,params))
