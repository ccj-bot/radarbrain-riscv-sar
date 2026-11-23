"""A runtime-specific exact RGB lookup for a declared planar video format; Y alone is not radar intensity."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from nx_cpu import _abi,P,I
from video_source import probe_video

def version():
    return subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0]
def color_contract(m):
    return {k:m.get(k,'unknown') for k in ('width','height','pix_fmt','color_range','color_space','chroma_location')}
def file_sig(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def curve_bank(rows):
    # The complete 256-luma response of each U,V pair is the key, not just one sample.
    seen={};lookup=np.empty(len(rows),'u2');bank=[]
    for i,r in enumerate(rows):
        key=r.tobytes();idx=seen.get(key)
        if idx is None:idx=len(bank);seen[key]=idx;bank.append(r.copy())
        lookup[i]=idx
    return lookup,np.stack(bank)
def generate(meta,dest,passes=4):
    if dest.exists() or dest.with_suffix('.json').exists() or passes<2:raise ValueError('fresh palette destination and >=2 permutations required')
    h,w=int(meta['height']),int(meta['width']);n=(h//2)*(w//2);count=1<<22
    if meta.get('pix_fmt')!='yuv420p' or h%2 or w%2 or min(h,w)<4 or h*w>4096**2:raise ValueError('even yuv420p geometry required')
    args=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','yuv420p','-video_size',f'{w}x{h}','-framerate','30']
    for k,flag,allowed in (('color_space','-colorspace',('bt709','smpte170m','bt470bg','bt2020nc')),('color_range','-color_range',('tv','pc'))):
        val=meta.get(k,'unknown')
        if val in allowed:args.extend([flag,val])
        elif val not in ('unknown','unspecified',None):raise ValueError('unqualified color metadata '+str(val))
    args+=['-i','pipe:0','-threads:v','1','-pix_fmt','rgb24','-c:v','rawvideo','-f','rawvideo','pipe:1']
    table=np.empty((256,256,256,3),'u1');flat=table.reshape(-1,3);frames=(count+n-1)//n;ar=np.arange(n,dtype='u4')
    mismatch=[]
    for run in range(passes):
        # Odd permutation of 2**22 distinct macroblocks. Every U,V is tested
        # with all 256 lumas, different neighboring chroma and parity on each pass.
        mult=(2796203,1800793,1234567,366917)[run%4];off=(5987+run*109951)&(count-1)
        def coords(frame):
            b=((ar+np.uint32(frame*n))*np.uint32(mult)+np.uint32(off))&np.uint32(count-1)
            u=(b>>14).astype('u1');v=((b>>6)&255).astype('u1');y=((b&63)<<2).astype('u1')
            return u.reshape(h//2,w//2),v.reshape(h//2,w//2),y.reshape(h//2,w//2)
        src=np.empty((frames,h*3//2,w),'u1')
        for i in range(frames):
            u,v,y=coords(i);yp=src[i,:h]
            for j in range(4):yp[j//2::2,j%2::2]=y+((j+run)%4)
            uv=src[i,h:].reshape(2,h//2,w//2);uv[0]=u;uv[1]=v
        cv=subprocess.run(args,input=memoryview(src).cast('B'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120,check=True);del src
        if len(cv.stdout)!=frames*h*w*3:raise RuntimeError('incorrect converter output length')
        rgb=np.frombuffer(cv.stdout,'u1').reshape(frames,h,w,3);different=0
        for i in range(frames):
            u,v,y=coords(i);uv=(u.astype('u4')<<16)|(v.astype('u4')<<8)
            for j in range(4):
                index=(uv|(y+((j+run)%4))).ravel();pix=rgb[i,j//2::2,j%2::2].reshape(-1,3)
                if run==0:flat[index]=pix
                else:different+=int(np.count_nonzero(np.any(flat[index]!=pix,axis=1)))
        mismatch.append(different);del rgb,cv
        if different:raise ValueError(('this converter is not a single Y,U,V lookup at this geometry',run,different))
    # Guard channel separability on the entire discrete cube. If it does not
    # hold, do not substitute an approximate BT.601 formula.
    if np.any(table[:,:,:,0]!=table[:1,:,:,0]) or np.any(table[:,:,:,2]!=table[:,:1,:,2]):raise ValueError('R/V or B/U separability failed')
    R=np.ascontiguousarray(table[0,:,:,0]);B=np.ascontiguousarray(table[:,0,:,2]);index,G=curve_bank(table[:,:,:,1].reshape(65536,256))
    np.savez(dest,r=R,b=B,gidx=index,g=G);conf={'kind':'system-ffmpeg-yuv420-to-rgb24-v1','contract':color_contract(meta),'ffmpeg':version(),'combinations':256**3,'permutations':passes,
        'mismatches_after_first':mismatch[1:],'unique_green_curves':len(G),'lookup_bytes':R.nbytes+B.nbytes+index.nbytes+G.nbytes,'sha256':file_sig(dest),
        'scope':'discrete decoder color conversion only; calibrated against the installed FFmpeg with known source format, full range/color metadata and raster size. Independently compare real decoded frames before use.'}
    dest.with_suffix('.json').write_text(json.dumps(conf,indent=2));print(json.dumps(conf),flush=True);return conf
class VideoColorTable:
    def __init__(self,path,meta):
        path=Path(path);self.cfg=json.loads(path.with_suffix('.json').read_text())
        if self.cfg['kind']!='system-ffmpeg-yuv420-to-rgb24-v1' or self.cfg['contract']!=color_contract(meta) or self.cfg['ffmpeg']!=version() or self.cfg['sha256']!=file_sig(path):raise ValueError('color table belongs to another machine/decoder contract or is corrupt')
        with np.load(path,allow_pickle=False) as z:self.r,self.b,self.gidx,self.g=(np.ascontiguousarray(z[k]) for k in ('r','b','gidx','g'))
        if self.r.shape!=(256,256) or self.b.shape!=(256,256) or self.gidx.shape!=(65536,) or self.g.ndim!=2 or self.g.shape[1]!=256 or self.gidx.max()>=len(self.g) or any(v.dtype!=np.uint8 for v in (self.r,self.b,self.g)) or self.gidx.dtype!=np.uint16:raise ValueError('invalid lookup arrays')
        self.h=meta['height'];self.w=meta['width']
    def rgb(self,image,out=None,lib=None):
        h,w=self.h,self.w
        if image.dtype!=np.uint8 or image.shape!=(h*3//2,w):raise ValueError('incorrect planar input')
        result=np.empty((h,w,3),'u1') if out is None else out
        if result.shape!=(h,w,3) or result.dtype!=np.uint8 or not result.flags.c_contiguous or not result.flags.writeable or np.shares_memory(image,result):raise ValueError('invalid RGB output')
        if lib is not None:
            if not image.flags.c_contiguous:raise ValueError('contiguous YUV planes required')
            fn=_abi(lib,'pi_yuv420_display',[I,I,I,P,P,P,P,P,P],I)
            if fn(h,w,4,image.ctypes.data,self.r.ctypes.data,self.b.ctypes.data,self.gidx.ctypes.data,self.g.ctypes.data,result.ctypes.data):raise RuntimeError('full color conversion failed')
            return result
        Y=image[:h];uv=image[h:].reshape(2,h//2,w//2)
        u,v=uv;green=self.gidx[(u.astype('u2')<<8)|v]
        for j in range(4):
            y=Y[j//2::2,j%2::2];dst=result[j//2::2,j%2::2];dst[:,:,0]=self.r[v,y];dst[:,:,1]=self.g[green,y];dst[:,:,2]=self.b[u,y]
        return result
    def prepare(self,plan,raw,out=None):
        if not plan._release.alive or (plan.h,plan.w)!=(self.h,self.w) or raw.shape!=(self.h*3//2,self.w) or raw.dtype!=np.uint8 or not raw.flags.c_contiguous:raise ValueError('wrong source/geometry')
        out=plan._buffer(out);fn=_abi(plan.lib,'pi_yuv420',[P,P,P,P,P,P,P],I)
        if fn(plan.handle,raw.ctypes.data,self.r.ctypes.data,self.b.ctypes.data,self.gidx.ctypes.data,self.g.ctypes.data,out.ctypes.data):raise RuntimeError('planar conversion failed')
        return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--video',type=Path,required=True);p.add_argument('--table',type=Path,required=True);p.add_argument('--passes',type=int,choices=[2,3,4],default=4);a=p.parse_args();generate(probe_video(a.video),a.table,a.passes)
