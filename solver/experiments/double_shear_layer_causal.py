"""Locked raw production runner for the historical Double Shear Layer."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from solver.cases.double_shear_layer import PRODUCTION_FINAL_TIME, PRODUCTION_GRID, frozen_variants, initial_state, protocol_manifest, validate_variant_lock
from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.core.finite_volume import finite_volume_rhs
from solver.core.implicit_integrator import ImplicitStepFailure, advance_backward_euler_jfnk
from solver.core.time_integrator import stable_timestep
from solver.diagnostics.double_shear_layer import activation_budget, conserved_integrals, periodic_vorticity, seeded_mode_amplitude, shear_thickness, vorticity_metrics
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux

def launch_matrix(): return frozen_variants()
def checkpoint_steps(steps: int) -> tuple[int,...]: return tuple(sorted({round(steps*f) for f in (0,.1,.2,.4,.6,.8,1)}))
def _json(path, value): path.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def _csv(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}));w.writeheader();w.writerows(rows)
def _row(state,mesh,gas,name,qaa,qat,step,time):
    p=conservative_to_primitive(state,gas); omega=periodic_vorticity(p[...,1],p[...,2],mesh)
    return {'variant':name,'q_aa':qaa,'q_at':qat,'step':step,'time':time,'finite_state':bool(np.all(np.isfinite(state))),**conserved_integrals(state,mesh,gas),**vorticity_metrics(omega,mesh),**shear_thickness(p[...,1],mesh),'seeded_mode_amplitude':seeded_mode_amplitude(p[...,2],mesh),**activation_budget(state,mesh,gas,q_aa=qaa,q_at=qat)}
def run_experiment(output_root: str|Path):
    root=Path(output_root); root.mkdir(parents=True,exist_ok=True)
    if any((root/n).exists() for n,*_ in frozen_variants()): raise FileExistsError('refusing to reuse variant directories')
    gas=IdealGas(gamma=1.4); mesh,initial=initial_state(n=PRODUCTION_GRID,gas=gas); dt0=stable_timestep(initial,mesh,gas,1.0); steps=int(np.ceil(PRODUCTION_FINAL_TIME/dt0)); dt=PRODUCTION_FINAL_TIME/steps; checkpoints=set(checkpoint_steps(steps)); rows=[]
    for name,qaa,qat in frozen_variants():
        validate_variant_lock(name,qaa,qat); d=root/name; (d/'checkpoints').mkdir(parents=True); (d/'source_data').mkdir(); (d/'activation').mkdir(); data=[]
        def retain(state,history):
            step=len(history.times)-1; record=_row(state,mesh,gas,name,qaa,qat,step,history.times[-1]);data.append(record)
            if step in checkpoints: np.savez_compressed(d/'checkpoints'/f'checkpoint_{step:06d}.npz',state=state,time=history.times[-1],step=step)
        retain(initial,type('H',(),{'times':[0.]})())
        rhs=lambda s: finite_volume_rhs(s,mesh,BoundarySet.periodic(),lambda l,r,n,g: proposed_cross_mode_flux(l,r,n,g,q_aa=qaa,q_at=qat),gas)
        try:
            final,history=advance_backward_euler_jfnk(initial,PRODUCTION_FINAL_TIME,steps,rhs,gas,on_accepted_step=retain)
            status={'variant':name,'q_aa':qaa,'q_at':qat,'status':'COMPLETED','accepted_step_count':steps,'last_physical_stored_time':float(history.times[-1]),'dt':dt}
        except Exception as e:
            accepted=len(data)-1; status={'variant':name,'q_aa':qaa,'q_at':qat,'status':'NUMERICAL_COMPLETION_LIMIT' if isinstance(e,ImplicitStepFailure) else 'EXECUTION_ARTIFACT_FAILURE','accepted_step_count':accepted,'last_physical_stored_time':float(data[-1]['time']),'exception_type':type(e).__name__,'exception_message':str(e),'dt':dt,'no_solver_rescue_attempted':True}
        _csv(d/'source_data'/'trajectory.csv',data);_csv(d/'activation'/'activation_audit.csv',data);_json(d/'source_data'/'status.json',status);rows.append(status)
        if status['status']!='COMPLETED': break
    manifest={'protocol':{**protocol_manifest(),'computed_initial_cfl_dt':dt0,'steps':steps,'dt':dt,'checkpoints':sorted(checkpoints)},'variants':rows};_json(root/'run_manifest.json',manifest);return manifest
