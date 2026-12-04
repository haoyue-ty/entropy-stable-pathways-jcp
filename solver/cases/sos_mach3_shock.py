import numpy as np
from solver.core.boundary import Boundary,BoundarySet
from solver.core.euler import IdealGas,primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import advance_ssp_rk3
from solver.cases._sos import audited_flux,metrics
def run_mach3_shock(nx=200,final_time=.02):
 gas=IdealGas(); mesh=CartesianMesh(nx=nx); M=3.; a=np.sqrt(gas.gamma); r=(gas.gamma+1)*M*M/((gas.gamma-1)*M*M+2); pp=1+2*gas.gamma*(M*M-1)/(gas.gamma+1); x=(np.arange(nx)+.5)/nx
 p=np.empty((1,nx,4)); p[...,0]=np.where(x<.5,1.,r); p[...,1]=np.where(x<.5,M*a,M*a/r); p[...,2]=0; p[...,3]=np.where(x<.5,1.,pp); audit=[0.]; b=BoundarySet(Boundary('inflow',p[0,0]),Boundary('outflow'),Boundary('periodic'),Boundary('periodic'))
 u,_=advance_ssp_rk3(primitive_to_conservative(p,gas),final_time,mesh,b,audited_flux(audit),gas,.15); return metrics(u,gas,audit)
