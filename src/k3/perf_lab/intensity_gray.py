"""Single-channel intensity stage for complex frames. Orientation and intensity recipe are explicit."""
import ctypes,weakref
from pathlib import Path
import numpy as np

class GrayRenderer:
    def __init__(self,library,shape,threads=4,adaptive=True,gamma=1.,flip_y=True,certify=False,predict=False):
        self.shape=tuple(shape)
        if len(self.shape)!=2:raise ValueError('expected a 2-D frame')
        lib=self.lib=ctypes.CDLL(str(Path(library).resolve()));I=ctypes.c_int;P=ctypes.c_void_p
        lib.gray_create.argtypes=[I,I,I,I,ctypes.c_double,I];lib.gray_create.restype=P
        lib.gray_free.argtypes=[P];lib.gray_free.restype=None
        lib.gray_apply.argtypes=[P,P,P,I,I,P];lib.gray_apply.restype=I
        self.has_power=hasattr(lib,'gray_power')
        if self.has_power:lib.gray_power.argtypes=[P,P,P,I,P];lib.gray_power.restype=I
        self.handle=lib.gray_create(*self.shape,threads,int(adaptive),gamma,int(flip_y))
        if not self.handle:raise ValueError('invalid frame/transfer settings')
        self._release=weakref.finalize(self,lib.gray_free,self.handle)
        self.dynamic=np.zeros(3,np.float64)
        self.certify=certify
        self.predict=predict
        if predict and not certify:self.close();raise ValueError('a sample may only propose a mode checked on the complete frame')
        if certify:
            if not hasattr(lib,'gray_set_certification') or not adaptive:self.close();raise ValueError('histogram proof requires adaptive power LUT and matching native library')
            lib.gray_set_certification.argtypes=[P,I];lib.gray_set_certification.restype=None;lib.gray_set_certification(self.handle,1)
            lib.gray_cert_stats.argtypes=[P,P];lib.gray_cert_stats.restype=None
            if predict:
                lib.gray_set_prediction.argtypes=[P,I];lib.gray_set_prediction.restype=None;lib.gray_set_prediction(self.handle,1)
                lib.gray_predict_stats.argtypes=[P,P];lib.gray_predict_stats.restype=None
    def certification_stats(self):
        if not self.certify or not self._release.alive:return {}
        v=np.zeros(5,'u8');self.lib.gray_cert_stats(self.handle,v.ctypes.data)
        r=dict(zip(('attempts','proved','full_histograms','last_mode','last_partition_boundaries'),map(int,v)))
        if self.predict:
            x=np.zeros(2,'u8');self.lib.gray_predict_stats(self.handle,x.ctypes.data);r.update(fresh_proposals=int(x[0]),fresh_proofs=int(x[1]))
        if hasattr(self.lib,'gray_deferred_stats'):
            f=self.lib.gray_deferred_stats;f.argtypes=[ctypes.c_void_p,ctypes.c_void_p];f.restype=None
            x=np.zeros(4,'u8');f(self.handle,x.ctypes.data);r.update(coarse_attempts=int(x[0]),coarse_proofs=int(x[1]),fallback_scratch_bytes=int(x[2]),uniform_histogram_points=int(x[3]))
        return r
    def apply(self,frame,out=None,reference=False,fast_hypot=True,power=False):
        if not self._release.alive:raise RuntimeError('closed')
        frame=np.asarray(frame)
        if frame.dtype not in (np.complex64,np.complex128) or frame.shape!=self.shape:raise ValueError('wrong complex frame')
        frame=np.ascontiguousarray(frame)
        if out is None:out=np.empty(self.shape,np.uint8)
        if out.dtype!=np.uint8 or out.shape!=self.shape or not out.flags.c_contiguous or not out.flags.writeable or np.shares_memory(frame,out):raise ValueError('invalid output')
        mode=0 if reference else (2 if fast_hypot else 1)
        args=(self.handle,frame.ctypes.data,out.ctypes.data,int(frame.dtype==np.complex128))
        if power:
            if not self.has_power or reference:raise ValueError('power lookup requires its native library and a non-reference call')
            status=self.lib.gray_power(*args,self.dynamic.ctypes.data)
        else:status=self.lib.gray_apply(*args,mode,self.dynamic.ctypes.data)
        if status:raise RuntimeError('gray conversion failed')
        return out
    def close(self):self._release()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def reference_gray(frame,adaptive=True,gamma=1.,flip_y=True):
    # Positive rounding, matching std::round, and first winning nonzero histogram bin.
    z=np.asarray(frame,dtype=np.complex128);v=np.hypot(z.real,z.imag);v[~np.isfinite(v)]=0.
    m=float(v.max())
    if m<=1e-12:return np.zeros(z.shape,np.uint8)
    v=v/m;e=gamma
    if adaptive:
        counts=np.bincount((v*255).astype(int).ravel(),minlength=256)
        best=1+int(np.argmax(counts[1:]));e*=np.log(.2)/np.log(best/256.)
    if abs(e-1)>1.e-12:v=np.power(v,e)
    gray=np.floor(v*255+.5).clip(0,255).astype('u1')
    return gray[::-1].copy() if flip_y else gray
