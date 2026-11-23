"""Fixed-geometry RCMC descriptors and a strip-only range/azimuth transform for K3."""
import ctypes
from pathlib import Path
import weakref
import numpy as np
from rda_selected import SelectedRDA

class RdaLutPlan:
    """Input arrays are complex64; not reentrant (one FFT workspace per plan)."""
    def __init__(self,library,plan,range_fft,echo_cols,threads=4,inverse_operator=None):
        self.p=plan;self.range_fft=int(range_fft);self.nr=int(echo_cols);self.threads=int(threads)
        self.inverse_operator=inverse_operator
        if inverse_operator is not None and not inverse_operator.matches(plan):raise ValueError('inverse geometry mismatch')
        self.inverse=SelectedRDA(plan,False).inverse if inverse_operator is None else None
        self.lib=lib=ctypes.CDLL(str(Path(library).resolve()))
        C=np.ctypeslib.ndpointer(dtype=np.complex64,flags='C_CONTIGUOUS')
        I32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');I=ctypes.c_int;P=ctypes.c_void_p
        lib.rda_strip_create.argtypes=[I,I,I,I,I,I,I32,I,I];lib.rda_strip_create.restype=P
        lib.rda_strip_free.argtypes=[P];lib.rda_strip_free.restype=None
        lib.rda_conv.argtypes=[P];lib.rda_conv.restype=I
        lib.rda_work_bytes.argtypes=[P];lib.rda_work_bytes.restype=ctypes.c_uint64
        lib.rda_strip_forward.argtypes=[P,C,C];lib.rda_strip_forward.restype=None
        lib.rda_lut_correct.argtypes=[C,I32,C,C,C,I,I];lib.rda_lut_correct.restype=None
        ns=plan['stop']-plan['start'];ix=np.ascontiguousarray(plan['indices'],np.int32);self.nk=len(ix)
        if self.threads<1 or ns<2 or self.nk*ns>np.iinfo(np.int32).max:raise ValueError('unsupported geometry')
        j=plan['lower'];w=plan['fraction'];mask=plan['mask']
        if j.shape!=w.shape or j.shape!=mask.shape or j.shape[0]!=self.nk or j.size>np.iinfo(np.int32).max or (j<0).any() or (j>=ns-1).any():raise ValueError('invalid interpolation descriptor')
        self.j=np.ascontiguousarray(j+np.arange(self.nk,dtype=np.int32)[:,None]*ns,dtype=np.int32)
        ph=plan['phase']*mask
        self.a=np.ascontiguousarray((1-w)*ph,dtype=np.complex64);self.b=np.ascontiguousarray(w*ph,dtype=np.complex64)
        self.selected=np.empty((self.nk,ns),'F');self.corrected=np.empty_like(self.a);self.ns=ns
        self.handle=lib.rda_strip_create(plan['nm'],self.nr,self.range_fft,plan['naz'],plan['start'],ns,ix,len(ix),self.threads)
        if not self.handle:raise RuntimeError('could not build RDA FFT plan')
        self._release=weakref.finalize(self,lib.rda_strip_free,self.handle)
        self.transform_length=lib.rda_conv(self.handle)
        self.descriptor_bytes=self.j.nbytes+self.a.nbytes+self.b.nbytes
        inv_bytes=self.inverse.nbytes if self.inverse is not None else inverse_operator.starts.nbytes+inverse_operator.weights.nbytes
        self.array_bytes=self.descriptor_bytes+inv_bytes+self.selected.nbytes+self.corrected.nbytes+lib.rda_work_bytes(self.handle)
    def close(self):self._release()
    def finish(self,selected):
        if not self._release.alive:raise RuntimeError('plan closed')
        if selected.shape!=self.selected.shape:raise ValueError('unexpected spectrum shape')
        self.lib.rda_lut_correct(np.ascontiguousarray(selected,dtype='F'),self.j,self.a,self.b,self.corrected,self.j.size,self.threads)
        return (self.inverse@self.corrected).T if self.inverse_operator is None else self.inverse_operator.apply(self.corrected)
    def render_compressed(self,h,fft):
        """Same FFT as SelectedRDA; isolates the effect of fusing RCMC descriptors."""
        p=self.p;n=p['naz'];m=p['nm']
        if h.shape!=(m,self.range_fft):raise ValueError('unexpected range profiles')
        strip=h[:,p['start']:p['stop']]
        buf=np.zeros((self.ns,n),np.complex64);buf[:,:m-m//2]=strip[m//2:].T
        if m//2:buf[:,n-m//2:]=strip[:m//2].T
        return self.finish(fft(buf,axis=1)[:,p['indices']].T)
    def focus(self,echo):
        if not self._release.alive:raise RuntimeError('plan closed')
        if echo.shape!=(self.p['nm'],self.nr) or echo.dtype!=np.complex64:raise ValueError('expected complex64 [aperture, frequency]')
        self.lib.rda_strip_forward(self.handle,np.ascontiguousarray(echo),self.selected)
        return self.finish(self.selected)
