"""Reusable K3 geometry descriptors. No echo-dependent quantity is stored in the plan."""
import ctypes
from pathlib import Path
import weakref
import numpy as np

class DescriptorBP:
    """Use with a BackprojectionPlan for the same *fixed* grid, aperture, dr and carrier."""
    def __init__(self,library,geometry,mode='full',max_mib=512,kernel='tiled'):
        if mode not in ('full','packed','bank') or not 0<max_mib<=(1<<30):raise ValueError('invalid descriptor settings')
        self.strip=geometry.strip;self.shape=geometry.shape;self.nm=len(geometry.ap)
        lib=self.lib=ctypes.CDLL(str(Path(library).resolve()))
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        f=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
        I=ctypes.c_int;D=ctypes.c_double;P=ctypes.c_void_p;U=ctypes.c_uint64
        lib.bp_desc_create.argtypes=[d,d,I,d,I,I,I,D,D,I,I,U];lib.bp_desc_create.restype=P
        lib.bp_desc_bytes.argtypes=[P];lib.bp_desc_bytes.restype=U
        lib.bp_desc_bits.argtypes=[P];lib.bp_desc_bits.restype=I
        lib.bp_desc_free.argtypes=[P];lib.bp_desc_free.restype=None
        lib.bp_desc_apply.argtypes=[P,f,f,d,d];lib.bp_desc_apply.restype=None
        lib.bp_desc_block_apply.argtypes=[P,f,f,d,d,I,I];lib.bp_desc_block_apply.restype=I
        self.kernel=kernel
        if kernel not in ('tiled','register','packed-source') or (kernel!='tiled' and (mode!='bank' or not hasattr(lib,'bp_desc_alt'))):raise ValueError('unsupported BP execution kernel')
        if hasattr(lib,'bp_desc_alt'):lib.bp_desc_alt.argtypes=[P,f,f,d,d,I,I,I];lib.bp_desc_alt.restype=I
        budget=int(max_mib*1024**2);self.bank_info=None
        if mode=='bank':
            y,u,offset,self.bank_info=_bank_layout(geometry,budget)
            ny,nx=self.shape
            ix=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
            lib.bp_bank_create.argtypes=[d,I,d,I,I,ix,I,I,I,D,D,I,U];lib.bp_bank_create.restype=P
            self.handle=lib.bp_bank_create(u,len(u),y,ny,nx,offset,self.nm,self.strip.count,self.strip.first,geometry.dr,geometry.fc,geometry.threads,budget)
        else:
            self.handle=lib.bp_desc_create(geometry.x,geometry.y,geometry.x.size,geometry.ap,self.nm,self.strip.count,self.strip.first,geometry.dr,geometry.fc,geometry.threads,int(mode=='packed'),budget)
        if not self.handle:raise ValueError('descriptor plan exceeds budget or geometry/phase spacing is unsupported')
        self._release=weakref.finalize(self,lib.bp_desc_free,self.handle)
        self.table_bytes=lib.bp_desc_bytes(self.handle);self.fraction_bits=lib.bp_desc_bits(self.handle)
    def close(self):self._release()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def focus_strip(self,hr,hi):
        if not self._release.alive:raise RuntimeError('plan is closed')
        if hr.shape!=(self.nm,self.strip.count) or hr.shape!=hi.shape:raise ValueError('unexpected range strip')
        if self.kernel!='tiled':return self.focus_block(0,hr,hi)
        re=np.empty(self.shape,np.float64);im=np.empty_like(re)
        self.lib.bp_desc_apply(self.handle,hr,hi,re,im)
        return re+1j*im
    def focus(self,echo):
        if echo.shape!=(self.nm,self.strip.nr):raise ValueError('unexpected echo shape')
        return self.focus_strip(*self.strip.compress(echo))
    def focus_block(self,start,hr,hi):
        count=len(hr)
        if not self._release.alive or hr.ndim!=2 or hr.shape!=(count,self.strip.count) or hr.shape!=hi.shape or count<1 or not 0<=start<=self.nm-count:
            raise ValueError('invalid descriptor block')
        re=np.empty(self.shape,np.float64);im=np.empty_like(re)
        if self.kernel=='tiled':rc=self.lib.bp_desc_block_apply(self.handle,hr,hi,re,im,start,count)
        else:rc=self.lib.bp_desc_alt(self.handle,hr,hi,re,im,start,count,1 if self.kernel=='register' else 2)
        if rc:raise RuntimeError('block apply failed')
        return re+1j*im

def _bank_layout(g,budget):
    if len(g.shape)!=2 or g.shape[1]<2:raise ValueError('bank needs a rectilinear grid with at least two columns')
    ny,nx=g.shape;xx=g.x.reshape(ny,nx);yy=g.y.reshape(ny,nx)
    x=xx[0];y=np.ascontiguousarray(yy[:,0]);dx=(x[-1]-x[0])/(nx-1)
    # Only coalesce floating representations of the same physical displacement.
    # Bound the geometric drift in both range-bin units and carrier phase.
    tol=min(g.dr*1e-9,1e-8/max(1.,abs(4*np.pi*g.fc/3e8)))
    if not dx or np.max(abs(xx-(x[0]+np.arange(nx)*dx)))>tol/2 or not np.all(yy==y[:,None]):
        raise ValueError('bank needs uniformly spaced x and row-constant y; use packed or direct BP')
    offset=(g.ap-g.ap[0])/dx
    for p in range(1,257):
        label=np.rint(offset*p)
        if np.all(np.abs(label)<2**40) and np.max(abs(offset-label/p))*abs(dx)<=tol/2:break
    else:raise ValueError('aperture does not share a displacement lattice; use packed or direct BP')
    whole,frac=np.divmod(label.astype(np.int64),p);part=[];shifts=np.zeros(len(whole),np.int32);stride=0
    for key in np.unique(frac):
        rows=frac==key;lo,hi=int(whole[rows].min()),int(whole[rows].max());length=nx+hi-lo
        if (stride+length)*ny*16+4*len(whole)>budget or stride+length>=2**31:raise ValueError('shift bank exceeds requested budget')
        part.append((x[0]-g.ap[0])+(np.arange(-hi,nx-lo)-key/p)*dx)
        shifts[rows]=stride+hi-whole[rows];stride+=length
    return y,np.concatenate(part),shifts,{'denominator':p,'distinct_shifts':len(part),'row_samples':stride,'tolerance_m':tol}
