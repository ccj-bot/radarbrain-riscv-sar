"""Reusable spherical backprojection for a fixed grid and aperture (x/y in metres)."""
import ctypes
from pathlib import Path
import numpy as np
from range_strip import RangeStrip

class BackprojectionPlan:
    def __init__(self,library,x,y,aperture_x,dr,carrier_hz,echo_cols,range_fft,threads=8):
        x=np.asarray(x,np.float64);y=np.asarray(y,np.float64);ap=np.asarray(aperture_x,np.float64)
        if x.shape!=y.shape or not x.size or ap.ndim!=1 or not ap.size or not all(np.isfinite(v).all() for v in (x,y,ap)):
            raise ValueError('expected finite point coordinates and a 1-D aperture')
        if threads<1 or not np.isfinite([dr,carrier_hz]).all() or dr<=0:raise ValueError('invalid parameters')
        self.shape=x.shape;self.x=x.flatten();self.y=y.flatten();self.ap=ap.copy()
        for v in (self.x,self.y,self.ap):v.flags.writeable=False
        self.dr=dr;self.fc=carrier_hz;self.threads=threads
        self.strip=RangeStrip(self.x,self.y,self.ap,dr,echo_cols,range_fft)
        self.lib=ctypes.CDLL(str(Path(library).resolve()))
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');I=ctypes.c_int;D=ctypes.c_double
        self.lib.bp_strip.argtypes=[d,d,I,d,I,f,f,I,D,D,d,d,I,I];self.lib.bp_strip.restype=None
    def focus(self,echo):
        if echo.shape!=(len(self.ap),self.strip.nr):raise ValueError('expected [aperture, frequency] complex echo')
        hr,hi=self.strip.compress(echo)
        re=np.empty(self.x.size,np.float64);im=np.empty_like(re)
        self.lib.bp_strip(self.x,self.y,self.x.size,self.ap,len(self.ap),hr,hi,hr.shape[1],self.dr,self.fc,re,im,self.threads,self.strip.first)
        return (re+1j*im).reshape(self.shape)
