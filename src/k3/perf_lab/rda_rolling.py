"""Incremental complex RDA; emits local aperture-centered images on the reference RDA grid."""
import ctypes as ct
import time
import weakref
from pathlib import Path
import numpy as np

class RollingRDA:
    def __init__(self,whole,ring_library,block_chirps,dx_m,period_s,rebase_every=32):
        self.whole=whole;p=whole.p;m=p['nm'];b=int(block_chirps);self.b=b
        if b<1 or m%b or b>=m or not np.isfinite(dx_m) or not np.isfinite(period_s) or min(dx_m,period_s)<=0 or rebase_every<1:raise ValueError('uniform positive step and overlapping equal blocks required')
        if p.get('aperture_dx_m')!=dx_m:raise ValueError('position step does not match the RDA plan')
        self.dx=dx_m;self.dt=period_s;self.window=m//b;ix=np.ascontiguousarray(p['indices'],'i4')
        self.block=np.empty_like(whole.selected);self.z=np.empty_like(whole.selected)
        self.lib=lib=ct.CDLL(str(Path(ring_library).resolve()));I=ct.c_int;P=ct.c_void_p
        lib.rr_create.argtypes=[I]*7+[P];lib.rr_create.restype=P
        lib.rr_reset.argtypes=[P];lib.rr_reset.restype=None;lib.rr_free.argtypes=[P];lib.rr_free.restype=None
        lib.rr_push.argtypes=[P,P,P];lib.rr_push.restype=I;lib.rr_bytes.argtypes=[P];lib.rr_bytes.restype=ct.c_uint64
        self.finite=getattr(lib,'rr_echo_finite',None)
        if self.finite:self.finite.argtypes=[P,ct.c_size_t];self.finite.restype=I
        self.rh=lib.rr_create(p['naz'],whole.nk,whole.ns,b,self.window,whole.threads,rebase_every,ix.ctypes.data)
        if not self.rh:raise ValueError('rolling spectrum allocation rejected')
        self._ring_free=weakref.finalize(self,lib.rr_free,self.rh)
        self.front=whole.lib.rda_strip_create(b,whole.nr,whole.range_fft,p['naz'],p['start'],whole.ns,ix,len(ix),whole.threads)
        if not self.front:self._ring_free();raise ValueError('cannot build the short-block FFT')
        self._front_free=weakref.finalize(self,whole.lib.rda_strip_free,self.front);self.resets=0
        self.extra_bytes=lib.rr_bytes(self.rh)+whole.lib.rda_work_bytes(self.front)+self.block.nbytes+self.z.nbytes
        self.reset()
    def reset(self):
        if not self._ring_free.alive:raise RuntimeError('closed')
        self.lib.rr_reset(self.rh);self.next_id=None;self.next_time=None;self.next_x=None;self.epoch=None
    def _gap(self):self.resets+=1;self.reset()
    def push(self,first_chirp_id,times_s,positions_m,echo,phase_epoch,*,stage_times=None):
        if not self._front_free.alive or not self.whole._release.alive:raise RuntimeError('closed')
        if stage_times is not None:t0=time.perf_counter()
        t=np.asarray(times_s,np.float64);x=np.asarray(positions_m,np.float64);e=np.asarray(echo)
        if not isinstance(first_chirp_id,(int,np.integer)) or phase_epoch is None or t.shape!=(self.b,) or x.shape!=t.shape or e.shape!=(self.b,self.whole.nr) or e.dtype!=np.complex64 or not np.isfinite(t).all() or not np.isfinite(x).all():
            self._gap();raise ValueError('invalid coherent block')
        e=np.ascontiguousarray(e)
        if not (self.finite(e.ctypes.data,2*e.size) if self.finite else np.isfinite(e).all()):
            self._gap();raise ValueError('nonfinite echo')
        tt=max(self.dt*1e-5,4*np.spacing(max(1.,float(np.max(abs(t))))));xt=max(self.dx*1e-7,4*np.spacing(max(1.,float(np.max(abs(x))))))
        if np.any(abs(np.diff(t)-self.dt)>tt) or np.any(abs(np.diff(x)-self.dx)>xt):
            self._gap();raise ValueError('nonuniform time or aperture positions; this RDA plan does not apply')
        if self.next_id is not None and (self.next_id!=first_chirp_id or self.epoch!=phase_epoch or abs(self.next_time-t[0])>tt or abs(self.next_x-x[0])>xt):self._gap()
        if stage_times is not None:t1=time.perf_counter()
        self.whole.lib.rda_strip_forward(self.front,e,self.block)
        if stage_times is not None:t2=time.perf_counter()
        ready=self.lib.rr_push(self.rh,self.block.ctypes.data,self.z.ctypes.data)
        self.next_id=int(first_chirp_id)+self.b;self.next_time=float(t[-1])+self.dt;self.next_x=float(x[-1])+self.dx;self.epoch=phase_epoch
        if stage_times is not None:t3=time.perf_counter()
        img=self.whole.finish(self.z) if ready else None
        if stage_times is not None:stage_times.append([(t1-t0)*1000,(t2-t1)*1000,(t3-t2)*1000,(time.perf_counter()-t3)*1000])
        return img
    def close(self):self._front_free();self._ring_free()
