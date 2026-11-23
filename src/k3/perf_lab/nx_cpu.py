"""Offline NX profile on K3, with no connection to acquisition. One plan per geometry and caller."""
import ctypes as ct
import weakref
from pathlib import Path
import numpy as np

I=ct.c_int;D=ct.c_double;P=ct.c_void_p
def _native(path):
    return ct.CDLL(str(Path(path).resolve()))
def _abi(lib,name,args,ret):
    fn=getattr(lib,name);fn.argtypes=args;fn.restype=ret;return fn
def _out(arr,shape,dtype):
    if arr is None:return np.empty(shape,dtype)
    if arr.dtype!=np.dtype(dtype) or arr.shape!=tuple(shape) or not arr.flags.c_contiguous or not arr.flags.writeable:raise ValueError('invalid output buffer')
    return arr

class NxFront:
    """The rolling range ring can be shared only by windows of the same coherent stream."""
    def __init__(self,library,na,nr,threads=4,lane=0,az_tile=0):
        if lane not in range(4):raise ValueError('expected transport lane 0..3')
        self.na=int(na);self.nr=int(nr);self.lane=lane;lib=self.lib=_native(library)
        create=_abi(lib,'nx_front_create',[I,I,I],P);free=_abi(lib,'nx_front_free',[P],None)
        self._range=_abi(lib,'nx_range',[P,P,I,I,P],None);self._az=_abi(lib,'nx_azimuth',[P,P,I,P],None)
        self.handle=create(self.na,self.nr,int(threads))
        if not self.handle:raise ValueError('unsupported NX aperture or FFT dimensions')
        self._release=weakref.finalize(self,free,self.handle)
        self.az_tile=int(az_tile)
        if self.az_tile:
            try:
                if _abi(lib,'nx_front_strip_plan',[P,I],I)(self.handle,self.az_tile):raise ValueError('unsupported FFT strip width')
                self._az=_abi(lib,'nx_azimuth_strip',[P,P,I,P],None)
            except BaseException:self.close();raise
        self.ring=np.empty((na,nr),'D');self.spectrum=np.empty_like(self.ring);self.reset()
    def reset(self):
        self.nvalid=0;self.head=0;self.next_id=None;self.epoch=None;self.next_time=None;self.period=None
    def _words(self,words):
        w=np.asarray(words)
        if w.ndim!=3 or w.shape[1:]!=(self.nr,8) or w.dtype!=np.dtype('<i2') or not 0<len(w)<=self.na:raise ValueError('expected little-endian int16 [chirp,range,8]')
        if not self._release.alive:raise RuntimeError('closed')
        return np.ascontiguousarray(w)
    def full(self,words):
        w=self._words(words)
        if len(w)!=self.na:raise ValueError('incomplete single aperture')
        self.reset();self._range(self.handle,w.ctypes.data,self.na,self.lane,self.ring.ctypes.data)
        self._az(self.handle,self.ring.ctypes.data,0,self.spectrum.ctypes.data)
        return self.spectrum
    def push(self,words,first_chirp_id,times_s,period_s,phase_epoch):
        """Uniform coherent stream only; caller supplies actual timing/identity. Returns a borrowed spectrum."""
        try:
            w=self._words(words);t=np.asarray(times_s,np.float64)
            if not isinstance(first_chirp_id,(int,np.integer)) or phase_epoch is None or t.shape!=(len(w),) or not np.isfinite(t).all() or not np.isfinite(period_s) or period_s<=0:raise ValueError('invalid timing metadata')
            tol=max(1e-5*period_s,4*np.spacing(max(1.,float(np.max(np.abs(t))))))
            if np.any(abs(np.diff(t)-period_s)>tol):raise ValueError('nonuniform timing inside block')
        except (ValueError,RuntimeError):self.reset();raise
        if self.next_id is not None and (self.next_id!=first_chirp_id or self.epoch!=phase_epoch or self.period!=period_s or abs(t[0]-self.next_time)>tol):self.reset()
        first=min(len(w),self.na-self.head)
        self._range(self.handle,w.ctypes.data,first,self.lane,self.ring[self.head:].ctypes.data)
        if first<len(w):self._range(self.handle,w[first:].ctypes.data,len(w)-first,self.lane,self.ring.ctypes.data)
        self.head=(self.head+len(w))%self.na;self.nvalid=min(self.na,self.nvalid+len(w))
        self.next_id=int(first_chirp_id)+len(w);self.next_time=float(t[-1])+period_s;self.period=period_s;self.epoch=phase_epoch
        if self.nvalid<self.na:return None
        self._az(self.handle,self.ring.ctypes.data,self.head,self.spectrum.ctypes.data);return self.spectrum
    def close(self):self._release()

class NxRemap:
    """Port of the NX 40 m, ±60 degree fan; accepts complex spectra. Velocity/PRF are explicit scenarios."""
    def __init__(self,library,na,nr,velocity_mps,prf_hz,spacing_m,threads=4,mode='spline'):
        if mode not in ('bilinear','spline','spline-cell','spline-speed'):raise ValueError('unsupported NX interpolation')
        lib=self.lib=_native(library);self.input_shape=(int(na),int(nr));shape=np.empty(2,np.int32)
        create=_abi(lib,'nx_lut_create',[I,I,D,D,D,I,I,P],P);free=_abi(lib,'nx_lut_free',[P],None)
        self._exec=_abi(lib,'nx_lut_exec',[P,P,P],None);size=_abi(lib,'nx_lut_bytes',[P],ct.c_uint64)
        if mode=='spline-speed' and not hasattr(lib,'nx_set_velocity'):raise ValueError('speed retargeting needs a matching library')
        self.mode=mode;self.velocity_mps=velocity_mps
        self.handle=create(na,nr,velocity_mps,prf_hz,spacing_m,threads,{'bilinear':0,'spline':1,'spline-cell':2,'spline-speed':3}[mode],shape.ctypes.data)
        if not self.handle:raise ValueError('invalid geometry, speed, PRF or spacing')
        self._release=weakref.finalize(self,free,self.handle);self.shape=tuple(map(int,shape));self.plan_bytes=int(size(self.handle))
        if hasattr(lib,'nx_lut_compact'):
            self.active=_abi(lib,'nx_active_count',[P],I)(self.handle)
            self._compact=_abi(lib,'nx_lut_compact',[P,P,P],None);self._scatter=_abi(lib,'nx_scatter_gray',[P,P,P],None)
    def set_velocity(self,velocity_mps):
        if self.mode!='spline-speed' or not self._release.alive:raise RuntimeError('requires an open retargetable spline plan')
        changed=_abi(self.lib,'nx_set_velocity',[P,D],I)(self.handle,velocity_mps)
        if changed<0:raise ValueError('unsupported velocity; prior valid geometry retained')
        self.velocity_mps=velocity_mps;return bool(changed)
    def apply(self,spectrum,out=None):
        s=np.asarray(spectrum)
        if not self._release.alive:raise RuntimeError('closed')
        if s.shape!=self.input_shape or s.dtype!=np.complex128:raise ValueError('invalid NX spectrum')
        s=np.ascontiguousarray(s);out=_out(out,self.shape,np.complex128)
        if np.shares_memory(s,out):raise ValueError('overlapping buffers')
        self._exec(self.handle,s.ctypes.data,out.ctypes.data);return out
    def compact(self,spectrum,out=None):
        if not self._release.alive or not hasattr(self,'active'):raise RuntimeError('compact remapping unavailable')
        s=np.asarray(spectrum)
        if s.shape!=self.input_shape or s.dtype!=np.complex128:raise ValueError('invalid NX spectrum')
        s=np.ascontiguousarray(s);out=_out(out,(1,self.active),np.complex128)
        if np.shares_memory(s,out):raise ValueError('overlapping buffers')
        self._compact(self.handle,s.ctypes.data,out.ctypes.data);return out
    def compact_power(self,spectrum,out,power):
        if not self._release.alive or self.mode not in ('spline-cell','spline-speed'):raise ValueError('requires grouped, open spline plan')
        s=np.asarray(spectrum)
        if s.shape!=self.input_shape or s.dtype!=np.complex128:raise ValueError('invalid NX spectrum')
        s=np.ascontiguousarray(s);out=_out(out,(1,self.active),np.complex128);power=_out(power,out.shape,np.float64)
        if np.shares_memory(s,out) or np.shares_memory(power,s) or np.shares_memory(power,out):raise ValueError('overlapping spectrum, complex or power storage')
        mx=np.empty(1,'f8')
        if _abi(self.lib,'nx_compact_power',[P,P,P,P,P],I)(self.handle,s.ctypes.data,out.ctypes.data,power.ctypes.data,mx.ctypes.data):raise RuntimeError('paired spline and power evaluation failed')
        return float(mx[0])
    def scatter_gray(self,active,out=None):
        if not self._release.alive or not hasattr(self,'active'):raise RuntimeError('compact remapping unavailable')
        if active.shape!=(1,self.active) or active.dtype!=np.uint8:raise ValueError('wrong compact gray raster')
        a=np.ascontiguousarray(active);out=_out(out,self.shape,np.uint8)
        if np.shares_memory(a,out):raise ValueError('overlapping buffers')
        self._scatter(self.handle,a.ctypes.data,out.ctypes.data);return out
    def close(self):self._release()
