import numpy as np
from maswavespy.wavefield import RecordMC
from dispersion_transforms import compute_element_dc

fs=1000.0; ns=1000; n=12; dx=1.0; x1=4.0; f0=25.0; c0=180.0
t=np.arange(ns)/fs
x=x1+np.arange(n)*dx
rng=np.random.default_rng(42)
traces=np.column_stack([np.sin(2*np.pi*f0*(t-xi/c0)) + .08*rng.normal(size=ns) for xi in x])
record=RecordMC('synthetic','ridge',traces,n,'forward',dx,x1,fs,0)
ps=compute_element_dc(record,100,260,1,method='phase_shift')
fk=compute_element_dc(record,100,260,1,method='fdbf')
fi=int(np.argmin(abs(ps.f-f0)))
ps_ridge=float(ps.c[np.argmax(ps.A[fi])])
fk_ridge=float(fk.c[np.argmax(fk.A[fi])])
native=record.element_dc(cT_min=100,cT_max=260,cT_step=1)
ps_delta=float(np.max(np.abs(ps.A-native.A)))
print('injected_velocity',c0,'phase_shift_ridge',ps_ridge,'fdbf_ridge',fk_ridge)
print('phase_shift_vs_MASWavesPy_max_abs_difference',ps_delta)
assert abs(ps_ridge-c0)<=1 and abs(fk_ridge-c0)<=1 and ps_delta<1e-10
print('synthetic_two_transform_check PASS')
