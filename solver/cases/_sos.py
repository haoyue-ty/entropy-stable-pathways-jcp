import numpy as np
from solver.core.euler import pressure
from solver.fluxes.sos_v4 import sos_v4_flux_with_diagnostics
def audited_flux(audit):
 def flux(left,right,normal,gas):
  out,diagnostics=sos_v4_flux_with_diagnostics(left,right,normal,gas)
  audit[0]=max(audit[0],float(np.max(diagnostics['m'])))
  return out
 return flux
def metrics(state,gas,audit): return {'rho_min':float(state[...,0].min()),'p_min':float(pressure(state,gas).min()),'m_max':float(audit[0])}
