"""Exact detector footprint of a known NX fan raster. No full gray or RGB frame is built on the detection-only route."""
import ctypes as ct
import weakref
import numpy as np
from nx_cpu import _abi,I,P

class FanTensor:
    def __init__(self,remap,palette_input,gray_renderer,backend='scalar'):
        self.r=remap;self.plan=palette_input;self.gray=gray_renderer;self.active=remap.active
        if (palette_input.h,palette_input.w)!=remap.shape or gray_renderer.shape!=(1,self.active) or palette_input.levels!=256:raise ValueError('incompatible fan, palette or intensity geometry')
        l=palette_input.lib;self._free=_abi(l,'pi_fan_free',[P],None)
        screen=np.empty(self.active,'i4');_abi(remap.lib,'nx_screen_indices',[P,P],None)(remap.handle,screen.ctypes.data)
        create=_abi(l,'pi_fan_create',[P,P,I,P],P);num=np.empty(1,'i4')
        self.handle=create(palette_input.handle,screen.ctypes.data,self.active,num.ctypes.data)
        if not self.handle:raise ValueError('invalid fan footprint')
        self._release=weakref.finalize(self,self._free,self.handle);self.indices=np.empty(num[0],'i4')
        _abi(l,'pi_fan_indices',[P,P],None)(self.handle,self.indices.ctypes.data)
        if np.any(self.indices<0) or np.any(self.indices>=self.active) or np.any(np.diff(self.indices)<=0):raise RuntimeError('invalid compact source indices')
        self.indices.flags.writeable=False
        if backend not in ('scalar','spans','rvv','rvv-static'):raise ValueError('unknown detector footprint implementation')
        self.backend=backend;self.subset=np.zeros(len(self.indices)+1,'u1')
        self.owned={};self.constant_pixels=0
        if backend=='scalar':self._feed=_abi(l,'pi_fan_apply',[P,P,P],None)
        else:
            fn=_abi(l,'pi_fan_runs',[P,P,P,I],None);use_rvv=int(backend!='spans')
            self._feed=lambda f,s,x:fn(f,s,x,2 if self.owned.get(x) is not None else use_rvv)
        self._map=_abi(gray_renderer.lib,'gray_power_selected',[P,P,P,I,P,I,P],I)
    def seed_exclusive(self,tensor):
        """This slot must remain dedicated to this fan. Other writers may only render the same geometry/palette; call again after any unrelated overwrite."""
        if self.backend!='rvv-static':return
        if not self._release.alive or not self.plan._release.alive:raise RuntimeError('closed geometry')
        x=self.plan._buffer(tensor);ptr=x.ctypes.data
        seed=_abi(self.plan.lib,'pi_fan_seed',[P,P],ct.c_uint64)
        self.constant_pixels=int(seed(self.handle,ptr));self.owned[ptr]=x
    def prepare(self,compact_image,out=None):
        if not (self._release.alive and self.r._release.alive and self.plan._release.alive and self.gray._release.alive):raise RuntimeError('closed')
        z=np.asarray(compact_image)
        if z.shape!=(1,self.active) or z.dtype not in (np.complex64,np.complex128):raise ValueError('invalid compact complex image')
        z=np.ascontiguousarray(z);out=self.plan._buffer(out);self.subset[-1]=0
        if self._map(self.gray.handle,z.ctypes.data,self.subset.ctypes.data,int(z.dtype==np.complex128),self.indices.ctypes.data,len(self.indices),self.gray.dynamic.ctypes.data):raise RuntimeError('gray footprint failed')
        self._feed(self.handle,self.subset.ctypes.data,out.ctypes.data);return out
    def close(self):self.owned.clear();self._release()
    def _prepare_paired(self,z,power,maximum,out):
        """Internal paired producer path: power and maximum MUST come from compact_power for this same z and frame."""
        if not (self._release.alive and self.r._release.alive and self.plan._release.alive and self.gray._release.alive):raise RuntimeError('closed')
        if z.shape!=(1,self.active) or z.dtype!=np.complex128 or not z.flags.c_contiguous or power.shape!=z.shape or power.dtype!=np.float64 or not power.flags.c_contiguous:raise ValueError('incompatible paired buffers')
        out=self.plan._buffer(out);self.subset[-1]=0
        fn=_abi(self.gray.lib,'gray_cached_selected',[P,P,P,ct.c_double,P,P,I,P],I)
        if fn(self.gray.handle,z.ctypes.data,power.ctypes.data,maximum,self.subset.ctypes.data,self.indices.ctypes.data,len(self.indices),self.gray.dynamic.ctypes.data):raise RuntimeError('paired power lookup failed')
        self._feed(self.handle,self.subset.ctypes.data,out.ctypes.data);return out
