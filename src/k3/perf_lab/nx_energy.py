"""Exact NX spline powers and per-cell coefficients; no dense complex output on the normal path."""
import ctypes as ct
import weakref
import numpy as np
from nx_cpu import I,P,_abi,_out

class EnergyFrame:
    """One slot's current-frame values. The producer owns the shared remap derivative workspace.

    A consumer can read a finished slot while the producer fills a different slot.
    A slot must not be refilled while it is being consumed. Fixed spline-cell geometry only.
    """
    def __init__(self,remap,narrow=False,defer=False):
        if remap.mode!='spline-cell' or not remap._release.alive:raise ValueError('fixed, open spline-cell plan required')
        self.remap=remap;lib=remap.lib
        self.narrow=bool(narrow or defer);self.defer=bool(defer);self.bound=None
        create=_abi(lib,'nx_energy_deferred' if defer else 'nx_energy_create32' if narrow else 'nx_energy_create',[P],P);free=_abi(lib,'nx_energy_free',[P],None)
        self._run=_abi(lib,'nx_energy_run',[P,P],I);self._copy=_abi(lib,'nx_energy_copy',[P,P],I)
        self.handle=create(remap.handle)
        if not self.handle:raise ValueError('cannot allocate energy slot')
        self._release=weakref.finalize(self,free,self.handle)
        self.view=_abi(lib,'nx_energy_view',[P],P)(self.handle)
        self.nbytes=int(_abi(lib,'nx_energy_bytes',[P],ct.c_uint64)(self.handle));self.ready=False
    def bind(self,footprint):
        if not self.defer:return
        self._check(False)
        if footprint.r is not self.remap or not footprint._release.alive:raise ValueError('incompatible compact selection')
        ids=footprint.indices
        if _abi(self.remap.lib,'nx_energy_select',[P,P,I],I)(self.handle,ids.ctypes.data,len(ids)):raise ValueError('invalid detector selection')
        self.bound=footprint
    def deferred_stats(self):
        if not self.defer:return {}
        self._check();v=np.empty(6,'u8');_abi(self.remap.lib,'nx_energy_deferred_stats',[P,P],None)(self.handle,v.ctypes.data)
        return dict(zip(('full_cells','full_points','extra_selected_evaluations','range_fallback','cells','shared_detector_plan_bytes'),map(int,v)))
    def _check(self,need=True):
        if not self._release.alive or not self.remap._release.alive or (need and not self.ready):raise RuntimeError('energy slot is closed or has no completed frame')
    def update(self,spectrum):
        self._check(False);s=np.asarray(spectrum)
        if s.dtype!=np.complex128 or s.shape!=self.remap.input_shape:raise ValueError('spectrum belongs to a different NX profile')
        s=np.ascontiguousarray(s);self.ready=False
        if self._run(self.handle,s.ctypes.data):raise RuntimeError('energy remapping failed')
        self.ready=True;return self
    def complex(self,out=None):
        self._check();out=_out(out,(1,self.remap.active),np.complex128)
        if self._copy(self.handle,out.ctypes.data):raise RuntimeError('complex reconstruction failed')
        return out
    def gray(self,renderer,out=None,*,footprint=None):
        self._check()
        if not renderer._release.alive or renderer.shape!=(1,self.remap.active):raise ValueError('incompatible intensity geometry')
        if footprint is None:ids=None;count=0;out=_out(out,renderer.shape,np.uint8)
        else:
            if footprint.r is not self.remap or not footprint._release.alive or footprint.gray is not renderer:raise ValueError('footprint belongs to another remap or renderer')
            count=len(footprint.indices);ids=footprint.indices.ctypes.data;out=_out(out,(count,),np.uint8)
        fn=_abi(renderer.lib,'gray_energy',[P,P,P,P,I,P],I)
        if fn(renderer.handle,self.view,out.ctypes.data,ids,count,renderer.dynamic.ctypes.data):raise RuntimeError('energy to gray failed')
        return out
    def tensor(self,fan,out=None):
        if not fan.plan._release.alive:raise RuntimeError('closed detector geometry')
        target=fan.plan._buffer(out);self.gray(fan.gray,fan.subset[:-1],footprint=fan);fan.subset[-1]=0
        fan._feed(fan.handle,fan.subset.ctypes.data,target.ctypes.data);return target
    def close(self):self._release()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
