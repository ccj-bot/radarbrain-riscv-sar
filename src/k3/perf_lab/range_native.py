"""A reusable, single-caller native implementation of the RangeStrip transform."""
import ctypes,weakref
from pathlib import Path
import numpy as np

class NativeRangeStrip:
    def __init__(self,library,strip,threads=8):
        self.first,self.count,self.nr,self.nfft=strip.first,strip.count,strip.nr,strip.nfft
        self.m=strip.m;self.use_czt=strip.use_czt
        lib=self.lib=ctypes.CDLL(str(Path(library).resolve()));I=ctypes.c_int;P=ctypes.c_void_p
        lib.range_plan_create.argtypes=[I]*7+[P]*3;lib.range_plan_create.restype=P
        lib.range_plan_free.argtypes=[P];lib.range_plan_free.restype=None
        for f in (lib.range_execute_f64,lib.range_execute_f32):f.argtypes=[P,P,I,P,P];f.restype=None
        if self.use_czt:pre,k,post=strip.pre,strip.kernel,strip.post
        else:pre=k=None;post=strip.phase
        arr=[np.ascontiguousarray(v,np.complex128) if v is not None else None for v in (pre,k,post)]
        self.handle=lib.range_plan_create(self.nr,self.nfft,self.first,self.count,self.m if self.use_czt else self.nfft,threads,int(self.use_czt),*[v.ctypes.data if v is not None else None for v in arr])
        if not self.handle:raise RuntimeError('FFTW range plan failed')
        self._release=weakref.finalize(self,lib.range_plan_free,self.handle)
    def close(self):self._release()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def compress(self,echo,out=None):
        if not self._release.alive:raise RuntimeError('range plan closed')
        if echo.ndim!=2 or echo.shape[1]!=self.nr or echo.dtype not in (np.complex64,np.complex128):raise ValueError('expected complex [chirp, frequency]')
        if echo.shape[0]>2**31-1:raise ValueError('too many chirps')
        echo=np.ascontiguousarray(echo);shape=(echo.shape[0],self.count)
        if out is None:out=(np.empty(shape,'f'),np.empty(shape,'f'))
        if len(out)!=2 or any(q.shape!=shape or q.dtype!=np.float32 or not q.flags.c_contiguous or not q.flags.writeable for q in out) or np.shares_memory(*out) or any(np.shares_memory(echo,q) for q in out):raise ValueError('invalid output buffers')
        f=self.lib.range_execute_f64 if echo.dtype==np.complex128 else self.lib.range_execute_f32
        f(self.handle,echo.ctypes.data,echo.shape[0],out[0].ctypes.data,out[1].ctypes.data)
        return out
