"""Carry a versioned intensity/index plane to the detector; materialize only its input tensor."""
import ctypes,weakref
from pathlib import Path
import numpy as np

# A tensor can move between input geometries of the same model. Track which
# geometry last initialized its padding; weak references do not own the image or plan.
_padding_owner={}

def nx_rgb_table(levels=256,low_white=True):
    """Gray8 -> RGB actually emitted by NX image_writer, including its intermediate JET level."""
    if not isinstance(levels,(int,np.integer)) or not 2<=levels<=2**24:
        raise ValueError('invalid NX palette size')
    i=np.arange(256,dtype=np.float64)
    index=np.floor(i/255.*(levels-1)+.5)
    x=index/float(levels-1)
    rgb=np.stack([np.clip(1.5-np.abs(4*x-shift),0.,1.) for shift in (3,2,1)],axis=1)
    tab=np.floor(rgb*255.+.5).astype(np.uint8)
    if low_white:tab[index==0]=255
    return tab

def rgb_table(name):
    i=np.arange(256,dtype=np.int32)
    if name=='gray':
        return np.repeat(i[:,None],3,axis=1).astype(np.uint8)
    if name in ('nx-jet-white0','nx-jet','nx-jet15000-white0','nx-jet15000'):
        return nx_rgb_table(15000 if '15000' in name else 256,name.endswith('white0'))
    if name=='fpga-cusjet-v1.1':
        # HDL bit slices, including transitions at 32/96/160/224; do not substitute a library JET.
        u=((i&63)<<2)|3;v=((i&31)<<3)|7;t=np.zeros((256,3),np.uint8)
        t[1:32,2]=v[1:32];t[32:96,1]=u[32:96];t[32:96,2]=255
        t[96:160,0]=u[96:160];t[96:160,1]=255;t[96:160,2]=255-u[96:160]
        t[160:224,0]=255;t[160:224,1]=255-u[160:224]
        t[224:,0]=255;t[224:,1]=v[224:];t[224:,2]=v[224:]
        return t
    raise ValueError('unknown intensity mapping ID')

class DisplayPalette:
    """Expand Gray8 for a real display or file consumer, outside the detection path."""
    def __init__(self,library,table,threads=4):
        if np.asarray(table).shape!=(256,3) or np.asarray(table).dtype!=np.uint8:raise ValueError('expected a complete Gray8-to-RGB8 palette')
        self.table=np.array(table,dtype='u1',order='C',copy=True);self.nt=int(threads)
        self.lib=ctypes.CDLL(str(Path(library).resolve()));p=ctypes.c_void_p;i=ctypes.c_int
        self.fn=self.lib.pi_display8;self.fn.argtypes=[p,i,p,p,i];self.fn.restype=i
    def rgb(self,gray,out=None):
        z=np.asarray(gray)
        if z.dtype!=np.uint8 or z.ndim!=2 or not 0<z.size<=2147483647:raise ValueError('expected 2D Gray8')
        z=np.ascontiguousarray(z)
        if out is None:out=np.empty((*z.shape,3),'u1')
        if out.shape!=(*z.shape,3) or out.dtype!=np.uint8 or not out.flags.c_contiguous or not out.flags.writeable or np.shares_memory(z,out):raise ValueError('invalid RGB output')
        if self.fn(z.ctypes.data,z.size,self.table.ctypes.data,out.ctypes.data,self.nt):raise RuntimeError('display expansion failed')
        return out

class PaletteInput:
    """Pixels are in *source image orientation*. Use a separate plan per geometry/palette."""
    def __init__(self,library,shape,table,rotation=90,size=640,threads=4,model_hw=None):
        self.h,self.w=map(int,shape);self.size=int(size);self.rotation=rotation
        tab=np.asarray(table)
        if tab.ndim!=2 or tab.shape[1]!=3 or tab.dtype!=np.uint8 or not 0<len(tab)<=65536:raise ValueError('expected uint8 RGB lookup table')
        self.levels=len(tab);self.dtype=np.dtype('u1' if self.levels<=256 else 'u2')
        self.lib=lib=ctypes.CDLL(str(Path(library).resolve()))
        P=ctypes.c_void_p;I=ctypes.c_int
        lib.pi_create.argtypes=[I,I,I,I,I,P,I];lib.pi_create.restype=P
        lib.pi_create_crop.argtypes=[I,I,I,I,I,I,I,P,I];lib.pi_create_crop.restype=P
        lib.pi_rgb.argtypes=[P,P,P];lib.pi_rgb.restype=None
        self.has_rows=hasattr(lib,'pi_rgb_separable')
        if self.has_rows:lib.pi_rgb_separable.argtypes=[P,P,P];lib.pi_rgb_separable.restype=None
        lib.pi_free.argtypes=[P];lib.pi_free.restype=None
        lib.pi_apply.argtypes=[P,P,P,I,I];lib.pi_apply.restype=I
        table=np.ascontiguousarray(tab)
        self.oh,self.ow=(size,size) if model_hw is None else tuple(map(int,model_hw))
        self.handle=lib.pi_create_crop(self.h,self.w,rotation,self.size,self.oh,self.ow,threads,table.ctypes.data,self.levels)
        if not self.handle:raise ValueError('invalid preprocessing geometry')
        self._release=weakref.finalize(self,lib.pi_free,self.handle)
        rw,rh=(self.h,self.w) if rotation in (90,270) else (self.w,self.h);ratio=min(size/rw,size/rh)
        self.offsets=((size-self.ow)//2,(size-self.oh)//2)
        self.geometry=(ratio,round((size-round(rw*ratio))/2-.1)-self.offsets[0],round((size-round(rh*ratio))/2-.1)-self.offsets[1])
    def new_buffer(self):
        # Caller can double-buffer hot frames. Padding is initialized once; contents are not cached.
        return self._buffer(np.empty((1,3,self.oh,self.ow),np.float32))
    def preview(self,tensor):
        """Caller owns a fresh RGB8 image in source orientation, without padding; never aliases a reusable input slot."""
        if not self._release.alive or tensor.shape!=(1,3,self.oh,self.ow) or tensor.dtype!=np.float32 or not tensor.flags.c_contiguous:raise ValueError('invalid prepared tensor')
        ratio=self.geometry[0];result=np.empty((round(self.h*ratio),round(self.w*ratio),3),'u1')
        if not result.size:raise ValueError('empty detector content')
        fn=self.lib.pi_model_preview;fn.argtypes=[ctypes.c_void_p]*3;fn.restype=ctypes.c_int
        if fn(self.handle,tensor.ctypes.data,result.ctypes.data):raise RuntimeError('model preview conversion failed')
        return result
    def _buffer(self,out):
        if out is None:return self.new_buffer()
        if out.dtype!=np.float32 or out.shape!=(1,3,self.oh,self.ow) or not out.flags.c_contiguous or not out.flags.writeable:raise ValueError('invalid output buffer')
        key=id(out);entry=_padding_owner.get(key)
        if entry is None or entry[0]() is not out or entry[1]() is not self:
            out.fill(np.float32(114)/np.float32(255))
            def forget(ref):
                old=_padding_owner.get(key)
                if old is not None and old[0] is ref:_padding_owner.pop(key,None)
            _padding_owner[key]=(weakref.ref(out,forget),weakref.ref(self))
        return out
    def prepare(self,index,out=None,*,eager=False,rows=False):
        if not self._release.alive:raise RuntimeError('plan closed')
        x=np.asarray(index)
        if x.dtype!=self.dtype or x.shape!=(self.h,self.w):raise ValueError('wrong index type or geometry')
        if self.levels!=1<<(8*x.itemsize) and int(x.max())>=self.levels:raise ValueError('index outside lookup table')
        x=np.ascontiguousarray(x)
        out=self._buffer(out)
        if rows and (eager or not self.has_rows):raise ValueError('row reuse requires the matching native library')
        if self.lib.pi_apply(self.handle,x.ctypes.data,out.ctypes.data,int(x.itemsize==2),0 if eager else 2 if rows else 1):raise RuntimeError('preprocess failed')
        return out
    def prepare_rgb(self,rgb,out=None,*,rows=False):
        if not self._release.alive:raise RuntimeError('closed')
        a=np.asarray(rgb)
        if a.shape!=(self.h,self.w,3) or a.dtype!=np.uint8:raise ValueError('expected source RGB8 frame')
        a=np.ascontiguousarray(a);out=self._buffer(out)
        if rows and not self.has_rows:raise ValueError('row reuse requires the matching native library')
        fn=self.lib.pi_rgb_separable if rows else self.lib.pi_rgb
        fn(self.handle,a.ctypes.data,out.ctypes.data)
        return out
    def close(self):self._release()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
