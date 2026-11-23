"""v1.1 geometry metadata -> descriptor -> U16 magnitude interpolation; no bitstream claim."""
import ctypes,weakref
from pathlib import Path
import numpy as np

class V11Remap:
    def __init__(self,library,pixel_metadata,na=512,nr=1024,threads=4):
        meta=np.asarray(pixel_metadata);self.shape=meta.shape;self.na=na;self.nr=nr
        if meta.dtype!=np.uint64 or meta.size<1 or meta.size>=2**31:raise ValueError('expected v1.1 uint64 metadata')
        self.lib=lib=ctypes.CDLL(str(Path(library).resolve()));P=ctypes.c_void_p;I=ctypes.c_int
        lib.v11_create.argtypes=[P,I,I,I,I];lib.v11_create.restype=P
        lib.v11_speed.argtypes=[P,I,I,P];lib.v11_speed.restype=I
        lib.v11_apply.argtypes=[P,P,P,I,I,I];lib.v11_apply.restype=I
        lib.v11_apply_rvv.argtypes=[P,P,P,P];lib.v11_apply_rvv.restype=I
        lib.v11_free.argtypes=[P];lib.v11_free.restype=None
        m=np.ascontiguousarray(meta);self.handle=lib.v11_create(m.ctypes.data,m.size,na,nr,threads)
        if not self.handle:raise ValueError('cannot create metadata plan')
        self._release=weakref.finalize(self,lib.v11_free,self.handle);self.frame_config=None
    def set_speed(self,v_q4,q_scale=26564,*,export=False):
        if not self._release.alive:raise RuntimeError('closed')
        cfg=(int(v_q4),int(q_scale));out=np.empty(self.shape,'u8') if export else None
        if self.frame_config!=cfg or export:
            if self.lib.v11_speed(self.handle,*cfg,out.ctypes.data if export else None):raise ValueError('unsupported fixed point speed')
            self.frame_config=cfg
        return out
    def apply_rvv(self,magnitude,out=None,gray_table=None):
        if not self._release.alive or self.frame_config is None:raise RuntimeError('no active geometry')
        m=np.asarray(magnitude)
        if m.shape!=(self.na,self.nr) or m.dtype!=np.uint16:raise ValueError('expected uint16 [azimuth, range]')
        m=np.ascontiguousarray(m)
        if gray_table is not None:
            tab=np.asarray(gray_table)
            if tab.shape!=(65536,) or tab.dtype!=np.uint8 or not tab.flags.c_contiguous:raise ValueError('expected uint8 transfer table')
        dtype=np.uint8 if gray_table is not None else np.uint16
        if out is None:out=np.empty(self.shape,dtype)
        if out.shape!=self.shape or out.dtype!=dtype or not out.flags.c_contiguous or not out.flags.writeable or np.shares_memory(m,out) or (gray_table is not None and np.shares_memory(tab,out)):raise ValueError('invalid output')
        self.used_vector=bool(self.lib.v11_apply_rvv(self.handle,m.ctypes.data,out.ctypes.data,tab.ctypes.data if gray_table is not None else None))
        return out
    def apply(self,magnitude,out=None,*,regenerate=False):
        if not self._release.alive or self.frame_config is None:raise RuntimeError('no active geometry')
        m=np.asarray(magnitude)
        if m.shape!=(self.na,self.nr) or m.dtype!=np.uint16:raise ValueError('expected uint16 [azimuth, range]')
        m=np.ascontiguousarray(m)
        if out is None:out=np.empty(self.shape,'u2')
        if out.shape!=self.shape or out.dtype!=np.uint16 or not out.flags.c_contiguous or not out.flags.writeable or np.shares_memory(m,out):raise ValueError('invalid output')
        if self.lib.v11_apply(self.handle,m.ctypes.data,out.ctypes.data,*self.frame_config,int(regenerate)):raise ValueError('invalid configuration')
        return out
    def close(self):self._release()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def fan_metadata(x,y,dr,nr,halfangle_deg=60.):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float));r=np.hypot(x,y)
    if dr<=0 or nr<2 or nr>1024:raise ValueError('invalid range lattice')
    sin=np.divide(x,r,out=np.zeros_like(x),where=r>0);j=r/dr;floor=np.floor(j)
    valid=(r>0)&(y>=0)&(abs(sin)<=np.sin(np.deg2rad(halfangle_deg)))&(floor>=0)&(floor<nr-1)
    s=np.rint(sin*2**17).clip(-2**17,2**17-1).astype('i8')
    tr=np.rint((j-floor)*65536).clip(0,65535).astype('u8')
    return (valid.astype('u8')<<63)|((s.astype('u8')&0x3ffff)<<45)|((floor.astype('u8')&1023)<<35)|(tr<<19)

def fpga_stretch_lut(knee,gain_q8):
    if not(0<=knee<=65535 and 0<=gain_q8<=65535):raise ValueError('uint16 display parameters required')
    v=np.arange(65536,dtype='i8');scaled=((np.maximum(0,v-knee)*gain_q8+128)>>8)
    return np.where(v==0,0,np.minimum(255,1+scaled)).astype('u1')
