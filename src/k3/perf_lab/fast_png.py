"""Lossless Gray8 / indexed8 / RGB8 PNG encoding for one private preview writer."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct,zlib
import numpy as np

SIG=b'\x89PNG\r\n\x1a\n'
def chunk(kind,payload):
    return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(payload,zlib.crc32(kind)))
END=chunk(b'IEND',b'');IDCRC=zlib.crc32(b'IDAT')

class FastPNG:
    """Single caller; reuses scanlines, optional C compressor and bounded output arena across frames."""
    def __init__(self,backend,level=1,filtering='none',workers=2):
        if backend not in ('libdeflate','parallel-zlib') or not 0<=level<=9 or filtering not in ('none','sub','up') or not 1<=workers<=8:raise ValueError('invalid PNG writer settings')
        self.backend=backend;self.level=level;self.filter=filtering;self.workers=workers;self.shape=self.header_key=None
        self.lines=self.out=self.compressor=self.pool=None;self.closed=False
        if backend=='libdeflate':
            l=self.lib=ct.CDLL('libdeflate.so.0');P=ct.c_void_p;S=ct.c_size_t
            for name,args,res in [('alloc_compressor',[ct.c_int],P),('zlib_compress_bound',[P,S],S),('zlib_compress',[P,P,S,P,S],S),('crc32',[ct.c_uint32,P,S],ct.c_uint32),('free_compressor',[P],None)]:
                fn=getattr(l,'libdeflate_'+name);fn.argtypes=args;fn.restype=res
            self.compressor=l.libdeflate_alloc_compressor(level)
            if not self.compressor:raise RuntimeError('installed libdeflate rejected this compression level')
        else:self.pool=ThreadPoolExecutor(workers,thread_name_prefix='preview-deflate')
    def _part(self,arg):
        first,last,final=arg;raw=memoryview(self.lines[first:last]).cast('B')
        obj=zlib.compressobj(self.level,zlib.DEFLATED,-15)
        data=obj.compress(raw)+obj.flush(zlib.Z_FINISH if final else zlib.Z_SYNC_FLUSH)
        return (data,zlib.crc32(data,IDCRC),zlib.adler32(raw),len(raw))
    def save(self,path,mode,image,palette=None):
        if self.closed:raise RuntimeError('closed PNG writer')
        a=np.asarray(image);channels=3 if mode=='RGB' else 1
        if mode not in ('RGB','P','L') or a.dtype!=np.uint8 or not a.flags.c_contiguous or (channels==3 and (a.ndim!=3 or a.shape[2]!=3)) or (channels==1 and a.ndim!=2):raise ValueError('expected contiguous 8-bit pixels of the specified encoding')
        h,w=a.shape[:2]
        if min(h,w)<1 or h*(w*channels+1)>128*1024**2:raise ValueError('unsupported preview shape')
        if mode=='P':
            pal=np.asarray(palette)
            if pal.shape!=(256,3) or pal.dtype!=np.uint8:raise ValueError('a complete 256-entry original palette is required')
            colors=pal.tobytes()
        else:colors=b''
        key=(h,w,mode,colors)
        if key!=self.header_key:
            self.header=SIG+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,{'L':0,'RGB':2,'P':3}[mode],0,0,0))+(chunk(b'PLTE',colors) if colors else b'')
            self.header_key=key
        shape=(h,w*channels+1)
        if self.shape!=shape:
            self.lines=np.empty(shape,'u1');self.shape=shape
            self.lines[:,0]={'none':0,'sub':1,'up':2}[self.filter]
            if self.backend=='libdeflate':
                bound=self.lib.libdeflate_zlib_compress_bound(self.compressor,self.lines.nbytes);self.out=np.empty(bound,'u1')
        src=a.reshape(h,-1);dst=self.lines[:,1:]
        if self.filter=='none':dst[:]=src
        elif self.filter=='sub':
            dst[:,:channels]=src[:,:channels];np.subtract(src[:,channels:],src[:,:-channels],out=dst[:,channels:])
        else:dst[0]=src[0];np.subtract(src[1:],src[:-1],out=dst[1:])
        with Path(path).open('wb') as file:
            file.write(self.header)
            def put(payload,crc):
                file.write(struct.pack('>I4s',len(payload),b'IDAT'));file.write(payload);file.write(struct.pack('>I',crc))
            if self.backend=='libdeflate':
                size=self.lib.libdeflate_zlib_compress(self.compressor,self.lines.ctypes.data,self.lines.nbytes,self.out.ctypes.data,self.out.nbytes)
                if not size:raise RuntimeError('compressed data exceeded the advertised bound')
                put(memoryview(self.out)[:size],self.lib.libdeflate_crc32(IDCRC,self.out.ctypes.data,size))
            else:
                # PNG IDAT chunks concatenate into ONE zlib stream. All nonfinal
                # raw-deflate stripes end with a byte-aligned, nonfinal sync-flush block.
                # Every compressor starts without a dictionary; references never cross stripes.
                n=min(h,self.workers);parts=[(i*h//n,(i+1)*h//n,i+1==n) for i in range(n)]
                file.write(chunk(b'IDAT',b'\x78\x01'));a1=1;b1=0
                for data,crc,adler,length in self.pool.map(self._part,parts):
                    put(data,crc);a2=adler&65535;b2=adler>>16
                    b1=(b1+b2+(length%65521)*(a1-1))%65521;a1=(a1+a2-1)%65521
                file.write(chunk(b'IDAT',struct.pack('>I',(b1<<16)|a1)))
            file.write(END)
    def close(self):
        if not self.closed:
            self.closed=True
            if self.pool:self.pool.shutdown(wait=True)
            if self.compressor:self.lib.libdeflate_free_compressor(self.compressor);self.compressor=None
            self.lines=self.out=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
