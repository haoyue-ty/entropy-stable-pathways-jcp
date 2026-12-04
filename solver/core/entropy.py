"""Euler entropy variables and Chandrashekar two-point entropy-conservative flux."""
from __future__ import annotations
import numpy as np
from solver.core.euler import IdealGas, conservative_to_primitive
from solver.fluxes.common import from_local_flux, normalised_normal, to_local_state

def log_mean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left, right = np.asarray(left, float), np.asarray(right, float)
    if np.any(left <= 0) or np.any(right <= 0): raise ValueError("log mean requires positive values")
    x = (right-left)/(right+left)
    series=0.5*(left+right)*(1-x*x/3); exact=np.divide(right-left,np.log(right)-np.log(left),out=np.ones_like(x),where=np.abs(x)>=1e-8)
    return np.where(np.abs(x)<1e-8,series,exact)

def entropy_variables(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    primitive = conservative_to_primitive(state, gas); rho,u,v,p = np.moveaxis(primitive,-1,0)
    sigma = np.log(p)-gas.gamma*np.log(rho)
    return np.stack(((gas.gamma-sigma)/(gas.gamma-1)-rho*(u*u+v*v)/(2*p), rho*u/p, rho*v/p, -rho/p),axis=-1)

def chandrashekar_flux(left: np.ndarray,right: np.ndarray,normal: np.ndarray,gas: IdealGas)->np.ndarray:
    normal=normalised_normal(normal); l,r=to_local_state(left,normal),to_local_state(right,normal)
    pl,pr=conservative_to_primitive(l,gas),conservative_to_primitive(r,gas)
    rho_l,u_l,v_l,p_l=np.moveaxis(pl,-1,0); rho_r,u_r,v_r,p_r=np.moveaxis(pr,-1,0)
    beta_l,beta_r=rho_l/(2*p_l),rho_r/(2*p_r); rho_ln,beta_ln=log_mean(rho_l,rho_r),log_mean(beta_l,beta_r)
    u,v=(u_l+u_r)/2,(v_l+v_r)/2; p_tilde=(rho_l+rho_r)/(2*(beta_l+beta_r))
    mass=rho_ln*u; mn=u*mass+p_tilde; mt=v*mass
    energy=(1/(2*(gas.gamma-1)*beta_ln)-(u*u+v*v)/2)*mass+u*mn+v*mt
    return from_local_flux(np.stack((mass,mn,mt,energy),axis=-1),normal)
