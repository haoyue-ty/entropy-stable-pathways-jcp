"""Independent public-formula SOS-v4 Omega_5 flux reimplementation."""
from __future__ import annotations
import numpy as np
from solver.core.entropy import chandrashekar_flux, entropy_variables
from solver.core.euler import IdealGas, conservative_to_primitive, mach_number
from solver.fluxes.common import local_primitives, normalised_normal, to_local_state

M_STAR=5.0; BETA_A=11/20; C_TC=1/5; Q_S=66/5

def _sos_d0_square_root(m,mu):
    theta=m*np.sqrt(1+(1-m)**2); d=.5*m*(1-m)
    a11,a12,a22=theta+d,mu,theta-d
    determinant=a11*a22-a12*a12
    if np.any(determinant < -1e-12): raise ValueError("SOS-v4 D0 lost PSD")
    s=np.sqrt(np.maximum(determinant,0)); denominator=np.sqrt(2*theta+2*s)
    root=np.zeros(np.shape(m)+(4,4)); nonzero=denominator>0
    root[...,0,0]=np.divide(a11+s,denominator,out=np.zeros_like(denominator),where=nonzero)
    root[...,0,1]=np.divide(a12,denominator,out=np.zeros_like(denominator),where=nonzero)
    root[...,1,0]=root[...,0,1]
    root[...,1,1]=np.divide(a22+s,denominator,out=np.zeros_like(denominator),where=nonzero)
    root[...,2,2]=np.sqrt(m); root[...,3,3]=np.sqrt(m)
    return root

def sos_v4_entropy_metric(left,right,gas):
    pl,pr=conservative_to_primitive(left,gas),conservative_to_primitive(right,gas)
    rho_l,u_l,v_l,p_l=np.moveaxis(pl,-1,0); rho_r,u_r,v_r,p_r=np.moveaxis(pr,-1,0)
    rho,u,v,p=(rho_l+rho_r)/2,(u_l+u_r)/2,(v_l+v_r)/2,(p_l+p_r)/2; a=np.sqrt(gas.gamma*p/rho); k=.5*(u*u+v*v); g=np.sqrt(gas.gamma-1)
    C=np.zeros(np.shape(rho)+(4,4));C[...,0,0]=1;C[...,0,3]=-g;C[...,1,0]=u;C[...,1,1]=a;C[...,1,3]=-g*u;C[...,2,0]=v;C[...,2,2]=a;C[...,2,3]=-g*v;C[...,3,0]=k+a*a/(gas.gamma-1);C[...,3,1]=a*u;C[...,3,2]=a*v;C[...,3,3]=-g*k
    return C*np.sqrt(rho[...,None,None]/gas.gamma)

def sos_v4_dissipation(left,right,normal,gas):
    n=normalised_normal(normal); pl,pr=conservative_to_primitive(left,gas),conservative_to_primitive(right,gas)
    rho_l,u_l,v_l,p_l=np.moveaxis(pl,-1,0); rho_r,u_r,v_r,p_r=np.moveaxis(pr,-1,0)
    rho,u,v,p=(rho_l+rho_r)/2,(u_l+u_r)/2,(v_l+v_r)/2,(p_l+p_r)/2; a=np.sqrt(gas.gamma*p/rho)
    ll,rr=to_local_state(left,n),to_local_state(right,n); _,un_l,ut_l,_,_,_=local_primitives(ll,gas); _,un_r,ut_r,_,_,_=local_primitives(rr,gas)
    mu=(u*n[...,0]+v*n[...,1])/a; m=np.maximum(np.maximum(mach_number(left,gas),mach_number(right,gas)),np.abs(mu))
    if np.any(m>M_STAR): raise ValueError(f"SOS-v4 M_star domain exceeded: m={np.max(m)}")
    dp=(p_r-p_l)/(p_r+p_l); dn=(un_r-un_l)/a; dt=(ut_r-ut_l)/a; k_l=rho_l*p_l**(-1/gas.gamma); k_r=rho_r*p_r**(-1/gas.gamma); dc=(k_r-k_l)/(k_r+k_l)
    r0=_sos_d0_square_root(m,mu); A=np.zeros_like(r0);A[...,0,0]=BETA_A;A[...,1,1]=BETA_A;A[...,2,2]=C_TC*m;A[...,3,3]=C_TC*m; dhat=r0@A@np.swapaxes(r0,-1,-2); dhat[...,0,0]+=Q_S*(1-m/M_STAR)**2*(dp*dp+dn*dn);dhat[...,1,1]+=Q_S*(1-m/M_STAR)**2*(dp*dp+dn*dn)
    bn=np.zeros(np.shape(m)+(4,4)); bn[...,0,0]=1;bn[...,1,1]=n[...,0];bn[...,1,2]=-n[...,1];bn[...,2,1]=n[...,1];bn[...,2,2]=n[...,0];bn[...,3,3]=1
    C=sos_v4_entropy_metric(left,right,gas)
    dw=C@bn@(a[...,None,None]*dhat)@np.swapaxes(bn,-1,-2)@np.swapaxes(C,-1,-2); return .5*(dw+np.swapaxes(dw,-1,-2)),{"m":m,"j":(dp,dn,dt,dc)}

def sos_v4_flux_with_diagnostics(left,right,normal,gas):
    left,right=np.asarray(left),np.asarray(right)
    dw,diagnostics=sos_v4_dissipation(left,right,normal,gas)
    jump=entropy_variables(right,gas)-entropy_variables(left,gas)
    return chandrashekar_flux(left,right,normal,gas)-.5*(dw@jump[...,None])[...,0],diagnostics

def sos_v4_flux(left,right,normal,gas):
    return sos_v4_flux_with_diagnostics(left,right,normal,gas)[0]
