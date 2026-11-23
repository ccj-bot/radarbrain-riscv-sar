"""Screen near-boundary display pixels and recompute them with reference inverse tiles.

This is an explicitly experimental error budget for float32 FFTW/OpenBLAS.
The interpolation basis bound is checked separately. Roundoff, including sparse
versus full BLAS kernels, is evaluated on board; it is not a universal bit guarantee.
"""
import ctypes as ct
import weakref
import numpy as np
from nx_cpu import _abi,P,I,D

class GrayBoundaryReplay:
    def __init__(self,library,reference_inverse,approx,renderer,threads=4,roundoff=8e-6,tile=16,projection='tiles',native_levels=False):
        self.A=reference_inverse;self.inv=approx;self.renderer=renderer;self.roundoff=roundoff;self.tile=tile
        self.h,self.w=renderer.shape;self.k=self.A.shape[1]
        if self.A.shape!=(self.w,self.k) or self.A.dtype!=np.complex64 or approx.shape!=(self.k,self.h) or not 0<roundoff<1 or tile<1:raise ValueError('incompatible gray inverse geometry')
        if projection not in ('tiles','grouped','double','product','fma',*(f'block{k}' for k in range(8))):raise ValueError('unknown projection')
        self.projection=projection
        l=ct.CDLL(str(library));self.handle=_abi(l,'rg_create',[I,I,I],P)(self.h,self.w,threads)
        if not self.handle:raise ValueError('invalid guard geometry')
        self.release=weakref.finalize(self,_abi(l,'rg_free',[P],None),self.handle)
        self.level_stats=None
        if native_levels:
            _abi(l,'rg_optimize',[P,I],None)(self.handle,1);self.level_stats=_abi(l,'rg_mode_counts',[P,P],None)
        self.peaks=_abi(l,'rg_peak',[P,P,P,P],I);self.levels=_abi(l,'rg_levels',[P,D,P,P,P],I)
        self.fix=_abi(l,'rg_patch',[P,P,P,I,P],None);self.mask=np.empty((self.h,self.w),'u1');self.stats=np.zeros(2,'f8');self.n=approx.geometry[0]
        self.project=_abi(l,'rg_project',[P,P,P,I,P,I,I,P],None) if projection not in ('tiles','grouped') else None
        self.approx_out=np.empty((self.h,self.w),'F')
    def close(self):self.release()
    def mode_counts(self):
        if not self.level_stats:return {}
        x=np.zeros(2,'u8');self.level_stats(self.handle,x.ctypes.data);return {'reused_with_bounds':int(x[0]),'full_interval_histograms':int(x[1])}
    def apply(self,B,output=None):
        if not self.release.alive or B.shape!=(self.k,self.h) or B.dtype!=np.complex64:raise ValueError('invalid corrected spectrum')
        m=self.inv.apply(B,self.approx_out)
        out=output if output is not None else np.empty(m.shape,'u1')
        if out.shape!=m.shape or out.dtype!=np.uint8 or not out.flags.c_contiguous or not out.flags.writeable:raise ValueError('invalid Gray8 output')
        err=np.ascontiguousarray((self.inv.bound+self.roundoff)*(np.abs(B).sum(axis=0,dtype='f8')/self.n),'f8')
        reason=None;tiles={};ids0=ids1=np.empty(0,'i4');BT=None;group_count=0
        def fetch(ids):
            nonlocal BT,group_count
            if self.project:
                if BT is None:BT=np.ascontiguousarray(B.T)
                vals=np.empty(len(ids),'F');kind=(3+int(self.projection[5:])) if self.projection.startswith('block') else {'double':0,'product':1,'fma':2}[self.projection]
                self.project(self.handle,self.A.ctypes.data,BT.ctypes.data,self.k,ids.ctypes.data,len(ids),kind,vals.ctypes.data);return vals
            y,x=np.divmod(ids,self.w);key=(x//self.tile)*((self.h+self.tile-1)//self.tile)+y//self.tile
            if self.projection=='grouped':
                # At most ceil(width/tile) BLAS calls per pass. Retain row/column position within a tile.
                vals=np.empty(len(ids),'F');group=x//self.tile;order=np.argsort(group,kind='stable');sg=group[order]
                edges=np.r_[0,np.flatnonzero(np.diff(sg))+1,len(ids)];t=self.tile
                for lo,hi in zip(edges[:-1],edges[1:]):
                    ix=order[lo:hi];x0=int(sg[lo])*t;ys=y[ix];blocks=np.unique(ys//t)
                    cols=(blocks[:,None]*t+np.arange(t)).ravel();cols=cols[cols<self.h]
                    part=self.A[x0:x0+t]@np.ascontiguousarray(B[:,cols]);vals[ix]=part[x[ix]-x0,np.searchsorted(cols,ys)];group_count+=len(blocks)
                return vals
            order=np.argsort(key,kind='stable');sk=key[order];idx=np.r_[0,np.flatnonzero(np.diff(sk))+1,len(sk)];vals=np.empty(len(ids),'F')
            for lo,hi in zip(idx[:-1],idx[1:]):
                ix=order[lo:hi];k=sk[lo];x0=int(x[ix[0]])//self.tile*self.tile;y0=int(y[ix[0]])//self.tile*self.tile
                if k not in tiles:tiles[k]=self.A[x0:x0+self.tile]@np.ascontiguousarray(B[:,y0:y0+self.tile])
                vals[ix]=tiles[k][x[ix]-x0,y[ix]-y0]
            return vals
        def fallback(why):
            nonlocal reason
            reason=why;z=(self.A@B).T;self.renderer.apply(z,out);return out
        def output_meta():
            return {'fallback':reason,'peak_samples':len(ids0),'gray_boundary_samples':len(ids1),'tiles':len(tiles)+group_count,'max_budget':float(err.max())}
        if self.peaks(self.handle,m.ctypes.data,err.ctypes.data,self.mask.ctypes.data):
            return fallback('nonfinite'),output_meta()
        ids0=np.flatnonzero(self.mask).astype('i4')
        if not len(ids0) or len(ids0)>max(1024,out.size//20):return fallback('wide_peak'),output_meta()
        v=fetch(ids0);peak=float(np.hypot(v.real.astype('f8'),v.imag.astype('f8')).max())
        if not peak>1e-12:return fallback('low_peak'),output_meta()
        if self.levels(self.handle,peak,out.ctypes.data,self.mask.ctypes.data,self.stats.ctypes.data):return fallback('ambiguous_histogram'),output_meta()
        ids1=np.flatnonzero(self.mask).astype('i4')
        if len(ids1)>max(1024,out.size//25):return fallback('wide_quantizer_boundary'),output_meta()
        if len(ids1):
            vals=fetch(ids1);self.fix(self.handle,ids1.ctypes.data,vals.ctypes.data,len(ids1),out.ctypes.data)
        return out,output_meta()
