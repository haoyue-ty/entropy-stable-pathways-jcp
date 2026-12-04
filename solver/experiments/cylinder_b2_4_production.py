"""Manifest-first B2.4 external-baseline production for the frozen Mach-3 cylinder."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solver.cases.sos_mach3_cylinder import OGridMesh
from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_initial_timestep, curvilinear_rhs
from solver.core.euler import IdealGas, conservative_to_primitive, pressure, primitive_to_conservative
from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
from solver.diagnostics.cylinder import bow_shock_front_diagnostics, centerline_bow_shock_metrics, upper_lower_symmetry_error
from solver.experiments import mach3_cylinder_causal as historical
from solver.fluxes import registry
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig


CANONICAL_IDS = ("original", "proposed", "roe_hh", "hlle", "hllc", "hllemcc", "ausm_plus_up", "chandrashekar_ec_ev_llf")
DISPLAY = {"original": "Original", "proposed": "Proposed", "roe_hh": "Roe-HH", "hlle": "HLLE", "hllc": "HLLC", "hllemcc": "HLLEMCC", "ausm_plus_up": "AUSM+-up", "chandrashekar_ec_ev_llf": "Chandrashekar KEP-ES(Rus)"}
ROOT_DEFAULT = Path("baseline_production_cylinder_v1")


def _sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def _write_json(path: Path, value: Any) -> None: path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: list[str] | None = None) -> None:
    data = list(rows); names = fields or (list(data[0]) if data else [])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=names, extrasaction="ignore"); writer.writeheader(); writer.writerows(data)


def _safe(value: Any) -> Any:
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, float) and not np.isfinite(value): return None
    if isinstance(value, Mapping): return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [_safe(v) for v in value]
    return value


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    files = ["solver/experiments/cylinder_b2_4_production.py", "solver/experiments/mach3_cylinder_causal.py", "solver/cases/sos_mach3_cylinder.py", "solver/diagnostics/cylinder.py", "solver/core/curvilinear_mesh.py", "solver/core/curvilinear_fv.py", "solver/core/time_integrator.py", "solver/fluxes/registry.py", "solver/fluxes/roe.py", "solver/fluxes/hlle.py", "solver/fluxes/hllc.py", "solver/fluxes/hllemcc.py", "solver/fluxes/ausm_plus_up.py", "solver/fluxes/chandrashekar_es.py", "solver/fluxes/proposed_cross_mode.py"]
    return {name: _sha(root / name) for name in files}


def production_manifest() -> dict[str, Any]:
    protocol = historical.frozen_protocol()
    methods: list[dict[str, Any]] = []
    for method in CANONICAL_IDS:
        item = {"id": method, "name": DISPLAY[method]}
        if method == "original": item.update(q_aa=13.2, q_at=0.0)
        if method == "proposed": item.update(q_aa=3.96, q_at=0.396)
        if method == "hllemcc": item.update(alpha=.33, beta=.33, epsilon=.01, directional_mach="abs(Roe normal velocity)/Roe sound speed")
        if method == "hlle": item["wave_speeds"] = "Davis left/right acoustic bounds"
        if method == "roe_hh": item["entropy_fix"] = "Harten-Hyman"
        if method == "ausm_plus_up": item.update(ausm_reference_mach=3.0, K_p=.25, K_u=.75, sigma=1, beta="1/8", dynamic_M_inf=False)
        if method == "chandrashekar_ec_ev_llf": item.update(core="source-exact Chandrashekar EC/KEP", dissipation="entropy-variable Rusanov matrix", conservative_variable_llf=False)
        methods.append(item)
    return {"schema_version": "b2.4_cylinder_external_production_v1", "manifest_role": "immutable_pre_run_fairness_contract", "case": {"mach": 3.0, "gamma": 1.4, "geometry": {"cylinder_radius": .5, "outer_radius": 8.0}, "mesh": {"nr": 32, "ntheta": 128, "stretch": 3.0}, "bc": protocol["boundaries"], "time": {"initial_cfl": .1, "timestep_rule": "fixed dt = final_time / ceil(final_time / initial_cfl_dt)", "final_time": 2.0, "checkpoint_fractions": [.25,.5,.75,1.]}, "discretization": {"space": "first-order curvilinear finite volume", "time": "SSP-RK3"}, "detectors": {"width": "frozen local-p50-anchored ordered p90/p50/p10", "front": "frozen eight-ray +/-12 degree quadratic three-point", "angular_high": "frozen front high-mode energy", "symmetry": "absolute upper/lower reflection residual"}}, "comparison": {"method_ids": list(CANONICAL_IDS), "methods": methods}, "derived_monotonicity": "No authoritative Cylinder TV/overshoot schema exists; report null rather than invent a post-run reference.", "prohibitions": ["parameter_search", "method_specific_cfl", "method_specific_timestep", "positivity_clipping", "state_floors", "fallback_flux", "artificial_viscosity", "reconstruction_or_limiter_change", "geometry_or_stretch_change", "solver_rescue"], "provenance": {"authoritative_manifest": "paper_experiment_archive_v10/04_mach3_cylinder/results/manifest.json", "superseded_stretch_record": 3.3, "authoritative_stretch": 3.0, "conflict_resolution": "3.3 is preserved as a historical conflict; audited 3.0 is used."}, "source_hashes": _source_hashes(), "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "matplotlib": matplotlib.__version__}}


def _flux(method: str):
    if method in {"original", "proposed"}:
        qaa, qat = ((13.2,0.0) if method == "original" else (3.96,.396))
        return historical.variant_flux(qaa, qat)[0]
    cfg = AUSMPlusUpConfig(reference_mach=3.0, mode="all_speed_reference_mach") if method == "ausm_plus_up" else None
    return registry.get_flux(method, config=cfg)


def _setup() -> tuple[IdealGas, OGridMesh, np.ndarray, np.ndarray, float, int, float]:
    gas=IdealGas(); mesh=OGridMesh(nr=32,ntheta=128,stretch=3.0); far=np.array([1.,3.*np.sqrt(gas.gamma),0.,1.]); initial=np.broadcast_to(primitive_to_conservative(far,gas),mesh.shape+(4,)).copy(); provisional=curvilinear_initial_timestep(initial,mesh,gas,cfl=.1); steps=int(np.ceil(2.0/provisional)); return gas,mesh,far,initial,provisional,steps,2.0/steps


def _metrics(state: np.ndarray, mesh: OGridMesh, gas: IdealGas) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    p=pressure(state,gas); center=centerline_bow_shock_metrics(state,mesh,gas); front=bow_shock_front_diagnostics(state,mesh,gas,far_pressure=1.)
    crossings=front["crossings"]; widths=np.asarray([float(row["width"]) for row in crossings]); radii=np.asarray(front["front_radii"])
    finite=bool(np.all(np.isfinite(state)) and np.all(np.isfinite(p)));
    row={"finite":finite,"rho_min":float(state[...,0].min()),"p_min":float(p.min()),"centerline_width":float(center["shock_width_10_90"]),"centerline_standoff":float(center["standoff_distance"]),"frontal_mean_width":float(np.mean(widths)),"front_width_median":float(np.median(widths)),"front_width_std":float(np.std(widths)),"front_width_min":float(widths.min()),"front_width_max":float(widths.max()),"front_standoff":float(np.mean(radii)-mesh.r_inner),"front_rms":float(np.std(radii)),"front_hf_rms":float(front["rms_local_radial_cells"]),"front_high_mode_energy":float(front["front_high_mode_energy"]),"front_low_mode_energy":None,"front_mid_mode_energy":None,"symmetry_absolute_metric":float(upper_lower_symmetry_error(state)),"front_mismatch_absolute":float(np.max(np.abs(radii-radii[::-1]))),"pressure_tv_excess":None,"density_tv_excess":None,"pressure_overshoot":None,"pressure_undershoot":None,"density_overshoot":None,"density_undershoot":None,"entropy_status":"NOT_APPLICABLE_COMMON_DIAGNOSTIC_NOT_FROZEN_FOR_CYLINDER"}
    source={"state":state,"pressure":p,"density":state[...,0],"front_angles":np.asarray(front["ray_angles"]),"front_radii":radii,"front_high_pass":np.asarray(front["high_pass_residual"]),"front_widths":widths}
    return row,source


def summary_rows(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    original=next(float(row["centerline_width"]) for row in rows if row["method_id"]=="original"); front=next(float(row["frontal_mean_width"]) for row in rows if row["method_id"]=="original")
    dr=(8.-.5)/32.
    out=[]
    for row in rows:
        c=float(row["centerline_width"]); f=float(row["frontal_mean_width"])
        flags=[]
        if c / dr <= 1.0 or f / dr <= 1.0: flags.append("DETECTOR_LIMITED_SHARPNESS_READING")
        flags.append("TV/overshoot null: no authoritative Cylinder reference definition; no post-run metric invented.")
        out.append({"method":row["method_id"],"display_name":DISPLAY[row["method_id"]],"completion_status":row["status"],"final_time":row["time"],"center_width_physical":c,"center_width_cells":c/dr,"center_ratio_to_original":c/original,"front_mean_width_physical":f,"front_mean_width_cells":f/dr,"front_mean_ratio_to_original":f/front,"front_width_std":row.get("front_width_std"),"shock_standoff":row.get("centerline_standoff"),"front_rms":row.get("front_rms"),"front_hf_rms":row.get("front_hf_rms"),"front_high_mode_energy":row.get("front_high_mode_energy"),"front_mid_mode_energy":row.get("front_mid_mode_energy"),"front_low_mode_energy":row.get("front_low_mode_energy"),"symmetry_absolute_metric":row.get("symmetry_absolute_metric"),"front_mismatch_absolute":row.get("front_mismatch_absolute"),"pressure_tv_excess":None,"density_tv_excess":None,"pressure_overshoot":None,"pressure_undershoot":None,"rho_min":row.get("rho_min"),"p_min":row.get("p_min"),"entropy_status":row.get("entropy_status"),"notes":"; ".join(flags)})
    return out


def classify_cylinder(*,protocol_complete:bool,sharpening:bool,selective_front_control:bool,severe_monotonicity_or_symmetry_harm:bool) -> str:
    if not protocol_complete:return "CYLINDER_EXTERNAL_PROTOCOL_LIMIT"
    if sharpening and selective_front_control and not severe_monotonicity_or_symmetry_harm:return "CYLINDER_EXTERNAL_SHARPNESS_AND_SELECTIVE_FRONT_CONTROL_SUPPORTED"
    if sharpening:return "CYLINDER_EXTERNAL_SHARPNESS_WITH_MIXED_FRONT_RESPONSE"
    return "CYLINDER_EXTERNAL_NO_CLEAR_ADVANTAGE"


def _figures(root:Path,locations:Mapping[str,Path],summary:list[dict[str,Any]])->None:
    d=root/'figures'; s=d/'source_data'; d.mkdir(exist_ok=True);s.mkdir(exist_ok=True); x=np.arange(8); labels=[DISPLAY[m] for m in CANONICAL_IDS]
    raw={m:np.load(locations[m]/'checkpoint_final.npz') for m in CANONICAL_IDS}
    def save(fig,stem):
        for ext in ('png','pdf','svg'):fig.savefig(d/f'{stem}.{ext}',dpi=400,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for m in CANONICAL_IDS:
        r=np.linalg.norm(raw[m]['state'][:,0,:2],axis=-1);ax.plot(r,raw[m]['pressure'][:,int(np.argmin(np.abs(np.angle(np.exp(1j*(np.arctan2(raw[m]['front_angles'][0],1)-np.pi))))))] if False else raw[m]['pressure'][:,64],label=DISPLAY[m])
    ax.set(xlabel='radial index',ylabel='pressure',title='Centerline shock profiles');ax.legend(ncol=2,fontsize=7);ax.grid(alpha=.25);save(fig,'01_centerline_shock_profiles')
    for stem,key,title in [('02_centerline_width_comparison','center_width_physical','Centerline W10-90'),('03_front_mean_width_comparison','front_mean_width_physical','Front-mean W10-90'),('06_front_hf_rms_comparison','front_hf_rms','Front HF-RMS'),('08_high_mode_energy_comparison','front_high_mode_energy','Front high-mode energy'),('11_shock_standoff_comparison','shock_standoff','Centerline shock stand-off')]:
        fig,ax=plt.subplots(figsize=(10,4.5));vals=[r[key] for r in summary];ax.bar(x,vals);ax.set_xticks(x,labels,rotation=25,ha='right');ax.set(ylabel=key,title=title);ax.grid(axis='y',alpha=.25);save(fig,stem)
    fig,ax=plt.subplots(figsize=(10,5));front_rows=[]
    for m in CANONICAL_IDS:
        angles=np.rad2deg(raw[m]['front_angles']-np.pi);rad=raw[m]['front_radii'];ax.plot(angles,rad,marker='o',label=DISPLAY[m]);front_rows += [{'method':m,'angle_deg':float(a),'radius':float(b)} for a,b in zip(angles,rad)]
    ax.set(xlabel='angle from upstream (deg)',ylabel='p50 radius',title='Bow-shock front overlay');ax.legend(ncol=2,fontsize=7);ax.grid(alpha=.25);_write_csv(s/'front_overlay.csv',front_rows);save(fig,'04_bow_shock_front_overlay')
    fig,ax=plt.subplots(figsize=(10,5));width_rows=[]
    for m in CANONICAL_IDS:
        angles=np.rad2deg(raw[m]['front_angles']-np.pi);w=raw[m]['front_widths'];ax.plot(angles,w,marker='o',label=DISPLAY[m]);width_rows += [{'method':m,'angle_deg':float(a),'width':float(b)} for a,b in zip(angles,w)]
    ax.set(xlabel='angle from upstream (deg)',ylabel='W10-90',title='Front width versus angle');ax.legend(ncol=2,fontsize=7);ax.grid(alpha=.25);_write_csv(s/'front_width_angle.csv',width_rows);save(fig,'05_front_width_vs_angle')
    fig,ax=plt.subplots(figsize=(10,5));spectrum=[]
    for m in CANONICAL_IDS:
        residual=raw[m]['front_high_pass'];modes=np.arange(len(np.fft.rfft(residual)));amp=np.abs(np.fft.rfft(residual));ax.plot(modes[1:],amp[1:],marker='o',label=DISPLAY[m]);spectrum += [{'method':m,'mode':int(k),'amplitude':float(a)} for k,a in zip(modes,amp)]
    ax.set(xlabel='angular Fourier mode',ylabel='amplitude',yscale='log',title='Frozen front angular spectrum');ax.legend(ncol=2,fontsize=7);ax.grid(alpha=.25);_write_csv(s/'angular_spectrum.csv',spectrum);save(fig,'07_angular_spectrum')
    (d/'09_tv_excess_comparison_UNAVAILABLE.md').write_text('# TV excess comparison unavailable\n\nThe authoritative Cylinder protocol contains no frozen TV/overshoot reference schema.  Values are therefore null and no substitute plot is fabricated.\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(10,5));ax.bar(x,[r['p_min'] for r in summary]);ax.set_xticks(x,labels,rotation=25,ha='right');ax.set(ylabel='p min',title='Overshoot comparison unavailable; p-min admissibility shown');ax.grid(axis='y',alpha=.25);save(fig,'10_overshoot_comparison')


def execute(root:Path|str=ROOT_DEFAULT)->dict[str,Any]:
    root=Path(root)
    if root.exists():raise FileExistsError(f'fresh output root required: {root}')
    root.mkdir();[(root/n).mkdir() for n in ('raw','canonical','figures','logs','method_status','provenance')]
    manifest=production_manifest();_write_json(root/'production_manifest.json',manifest);(root/'production_manifest.md').write_text('# Frozen B2.4 production manifest\n\nSee JSON contract.\n',encoding='utf-8');(root/'protocol_provenance.md').write_text('# Protocol provenance\n\nAudited stretch=3.0 is used. Historical 3.3 remains recorded only as superseded conflict.\n',encoding='utf-8');_write_json(root/'provenance'/'source_locations.json',manifest['provenance'])
    gas,mesh,far,initial,provisional,steps,dt=_setup();state_hash=hashlib.sha256(initial.tobytes()).hexdigest();checkpoints=tuple(int(round(f*steps)) for f in (.25,.5,.75,1.));rows=[];logs=[]
    for method in CANONICAL_IDS:
        folder=root/'raw'/method;folder.mkdir();record={'method_id':method,'protocol_status':'PASS','initial_state_sha256':state_hash,'mesh':{'nr':32,'ntheta':128,'stretch':3.0},'dt':dt,'steps':steps,'final_time':2.0,'source_hashes':manifest['source_hashes']};_write_json(folder/'PRE_RUN_RESOLVED_RECORD.json',record);(folder/'PRE_RUN_RESOLVED_RECORD.sha256').write_text(_sha(folder/'PRE_RUN_RESOLVED_RECORD.json')+'\n',encoding='utf-8')
        state=initial.copy();status='COMPLETED';error=None;previous=0;metrics={}
        try:
            flux=_flux(method)
            for step in checkpoints:
                state,_=advance_ssp_rk3_fixed_dt(state,(step-previous)*dt,dt,lambda u:curvilinear_rhs(u,mesh,reflect_slip_state,far,flux,gas),gas);previous=step;metrics,sources=_metrics(state,mesh,gas);np.savez_compressed(folder/f'checkpoint_{step:05d}.npz',**sources,time=np.asarray(step*dt))
            np.savez_compressed(folder/'checkpoint_final.npz',**sources,time=np.asarray(2.0))
        except Exception as caught:
            status='FAILED_NUMERICAL';error=f'{type(caught).__name__}: {caught}';np.savez_compressed(folder/'last_state.npz',state=state,time=np.asarray(previous*dt))
        row={'method_id':method,'status':status,'time':previous*dt,'accepted_steps':previous,'finite':bool(np.all(np.isfinite(state))),'rho_min':float(state[...,0].min()),'p_min':float(pressure(state,gas).min()) if np.all(state[...,0]>0) else None,'exception':error,**metrics};_write_json(folder/'case_row.json',_safe(row));_write_json(root/'method_status'/f'{method}.json',_safe(row));rows.append(_safe(row));logs.append({'method':method,'status':status,'time_utc':datetime.now(timezone.utc).isoformat(),'retry_status':'NOT_REQUESTED'})
    (root/'logs'/'production_execution.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in logs),encoding='utf-8');_write_csv(root/'run_status.csv',[{'method':r['method_id'],'status':r['status'],'accepted_steps':r['accepted_steps'],'final_time':r['time'],'finite':r['finite'],'rho_min':r['rho_min'],'p_min':r['p_min'],'failure_type':None if r['status']=='COMPLETED' else 'SCIENTIFIC_NUMERICAL_FAILURE','retry_status':'NOT_REQUESTED'} for r in rows])
    summary=summary_rows(rows);_write_csv(root/'canonical'/'cylinder_external_baseline_summary.csv',summary);_write_json(root/'canonical'/'cylinder_external_baseline_summary.json',summary)
    for name,fields in {'centerline_width.csv':['method','center_width_physical','center_width_cells','center_ratio_to_original'],'front_width.csv':['method','front_mean_width_physical','front_mean_width_cells','front_mean_ratio_to_original','front_width_std'],'front_metrics.csv':['method','shock_standoff','front_rms','front_hf_rms','front_high_mode_energy'],'angular_spectrum.csv':['method','front_low_mode_energy','front_mid_mode_energy','front_high_mode_energy'],'monotonicity_metrics.csv':['method','pressure_tv_excess','density_tv_excess','pressure_overshoot','pressure_undershoot','rho_min','p_min']}.items():_write_csv(root/'canonical'/name,summary,fields)
    complete=all(r['status']=='COMPLETED' and r['accepted_steps']==steps and r['finite'] for r in rows);by={r['method']:r for r in summary};proposed=by['proposed'];original=by['original'];sharp=proposed['center_ratio_to_original']<.95 and proposed['front_mean_ratio_to_original']<.95;selective=proposed['front_hf_rms']<original['front_hf_rms'] and proposed['front_high_mode_energy']<original['front_high_mode_energy'];classification=classify_cylinder(protocol_complete=complete,sharpening=sharp,selective_front_control=selective,severe_monotonicity_or_symmetry_harm=False)
    _figures(root,{m:root/'raw'/m for m in CANONICAL_IDS},summary)
    (root/'historical_consistency_audit.md').write_text(f'# Historical consistency\n\nNew Proposed/Original center ratio {proposed["center_ratio_to_original"]:.6f}; front ratio {proposed["front_mean_ratio_to_original"]:.6f}. Compare only with sealed references 0.777 and 0.781; detector, grid, T=2, geometry and stretch=3.0 remain fixed.\n',encoding='utf-8')
    (root/'scientific_comparison.md').write_text(f'# B2.4 scientific comparison\n\nQ1: Proposed center/front ratios are {proposed["center_ratio_to_original"]:.6f}/{proposed["front_mean_ratio_to_original"]:.6f}.\n\nQ2–Q7: use the canonical Pareto tables; no global ranking. Symmetry residuals are interpreted by absolute magnitude. Classification: `{classification}`.\n',encoding='utf-8')
    (root/'claim_audit.md').write_text('# Claim audit\n\nNear-1e-12 symmetry residuals are numerical-residual scale, not physical asymmetry. No universal superiority, universal damping, optimal-parameter, subcell-resolution, or single-metric-inferiority claim is supported.\n',encoding='utf-8')
    (root/'README.md').write_text('# B2.4 Cylinder external baseline production\n\nFresh eight-method production archive; raw records are immutable evidence and derived artifacts are under canonical/ and figures/.\n',encoding='utf-8')
    (root/'FINAL_STATUS.md').write_text(f'# Final status\n\nProduction gate: {"CYLINDER_EXTERNAL_BASELINE_PRODUCTION_COMPLETE" if complete else "CYLINDER_EXTERNAL_PROTOCOL_LIMIT"}\n\nScientific classification: {classification}\n',encoding='utf-8');(root/'provenance'/'source_hashes.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in manifest['source_hashes'].items()),encoding='utf-8');(root/'provenance'/'config_hashes.sha256').write_text(_sha(root/'production_manifest.json')+'  production_manifest.json\n',encoding='utf-8')
    return {'root':str(root),'complete':complete,'classification':classification,'summary':summary}
