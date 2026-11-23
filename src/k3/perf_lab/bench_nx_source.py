"""Replay real historical bins individually; compare against the original NX CPU math compiled on this same K3."""
import argparse,ctypes as ct,hashlib,json,time
from pathlib import Path
import numpy as np
from nx_cpu import NxFront,NxRemap,_native,_abi,I,D,P
from intensity_gray import GrayRenderer
from palette_input import rgb_table

class Oracle:
    def __init__(self,path,na,nr,v,prf,spacing,nt):
        self.lib=l=_native(path);sh=np.empty(2,'i4');self.na=na;self.nr=nr
        self.h=_abi(l,'nx_ref_create',[I,I,D,D,D,I,P],P)(na,nr,v,prf,spacing,nt,sh.ctypes.data)
        if not self.h:raise RuntimeError('NX reference initialization failed')
        self.shape=tuple(map(int,sh))
        self.dtor=_abi(l,'nx_ref_free',[P],None);self.ff=_abi(l,'nx_ref_fft',[P,P,P],I)
        self.rm=_abi(l,'nx_ref_remap',[P,P,I,P],I);self.col=_abi(l,'nx_ref_color',[P,P,I,I,P],I)
        self.sp=np.empty((na,nr),'D');self.img=np.empty(self.shape,'D',order='F');self.rgb=np.empty((*self.shape,3),'u1')
    def fft(self,w):
        e=w[:,:,0].astype(np.complex128);e.imag=w[:,:,4]
        if self.ff(self.h,e.ctypes.data,self.sp.ctypes.data):raise RuntimeError('reference FFT failed')
        return self.sp
    def remap(self,spec,mode):
        if self.rm(self.h,spec.ctypes.data,int(mode=='spline'),self.img.ctypes.data):raise RuntimeError('reference remap failed')
        return self.img
    def color(self,img,levels=15000,white=True):
        im=np.asfortranarray(img)
        if self.col(self.h,im.ctypes.data,levels,int(white),self.rgb.ctypes.data):raise RuntimeError('reference rendering failed')
        return self.rgb
    def close(self):self.dtor(self.h)

def difference(actual,ref):
    den=float(abs(ref).max());delta=actual-ref
    return {'max_over_peak':float(abs(delta).max()/max(den,1.e-30)),'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(ref),1.e-30))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    for flag in ('oracle','front','remap','gray','output'):p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--spacing',type=float,default=.12);p.add_argument('--velocity',type=float,default=1.)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--rounds',type=int,default=9);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    ip=a.data/'imaging_input.json';meta=json.loads(ip.read_text());na,nr=meta['chirps_per_frame'],meta['adc_samples'];prf=meta['timing']['within_frame_prf_hz']
    if meta['schema']!='nx-radar-imaging-input/v1' or meta['sample_encoding']!='little_endian_int16_complex' or meta['bytes_per_chirp']!=nr*16 or meta['frames_per_bin']!=1:raise ValueError('wrong raw interface')
    files=sorted((a.data/meta['raw_directory']).glob('segment_*.bin'))
    if len(files)!=2 or any(f.stat().st_size!=na*nr*16 for f in files):raise ValueError('expected the two intact historical frames')
    arrays=[np.fromfile(f,'<i2').reshape(na,nr,8) for f in files];nt=a.threads
    stamp=time.perf_counter();ref=Oracle(a.oracle,na,nr,a.velocity,prf,a.spacing,nt);ref_init=1000*(time.perf_counter()-stamp)
    stamp=time.perf_counter();front=NxFront(a.front,na,nr,nt);front_init=1000*(time.perf_counter()-stamp)
    result={'input_names':[f.name for f in files],'input_sha256':[hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
            'interface_sha256':hashlib.sha256(ip.read_bytes()).hexdigest(),'chirps_per_frame':na,'range_samples':nr,'lane':0,
            'nominal_within_frame_prf_hz':prf,'frame_boundary_interval_us':meta['timing']['frame_boundary_interval_us'],
            'assumed_velocity_mps':a.velocity,'preview_geometry':{'range_m':40,'carrier_Hz':76e9,'angle_deg':[-60,60],'spacing_m':a.spacing},
            'shape_yx':list(ref.shape),'threads':nt,'plan_ms':{'NX_including_full_geometry':ref_init,'K3_FFT_only':front_init},
            'scope':'Two independent single physical frames. NX profile preview with scenario velocity and its 40 m/76 GHz display convention; no verified motion, cross-frame coherence, or calibrated SAR detection. Timing starts with in-memory 4I+4Q words, excludes disk/UDP, overlay and YOLO. Oracle copy through a C interface included.',
            'modes':{}}
    try:
        with GrayRenderer(a.gray,ref.shape,nt) as gray:
            dst=np.empty(ref.shape,'D');gray8=np.empty(ref.shape,'u1');tab=rgb_table('nx-jet15000-white0')
            rng=np.random.default_rng(9407);random=rng.integers(-1000,1001,(na,nr,8),dtype='i2')
            # Compare rendered pixels directly, on the measured frames and an independent random input.
            for mode in ('bilinear','spline'):
                t=time.perf_counter();fast=NxRemap(a.remap,na,nr,a.velocity,prf,a.spacing,nt,mode);build_ms=1000*(time.perf_counter()-t)
                try:
                    checks=[];color_checks=[]
                    for j,w in enumerate([*arrays,random]):
                        baseline=ref.fft(w);trial=front.full(w);es=difference(trial,baseline)
                        old=ref.remap(baseline,mode);z=fast.apply(trial,dst);ei=difference(z,old)
                        if not all(np.isfinite(v) and v<2e-10 for v in (*es.values(),*ei.values())):raise RuntimeError(('complex mismatch',mode,j,es,ei))
                        for levels,white in ((256,True),(15000,True),(15000,False)):
                            pal=rgb_table(('nx-jet15000' if levels==15000 else 'nx-jet')+('-white0' if white else ''))
                            ref_rgb=ref.color(old,levels,white);new_rgb=pal[gray.apply(z,gray8)]
                            mismatch=int(np.any(new_rgb!=ref_rgb,axis=2).sum())
                            color_checks.append({'input':j,'levels':levels,'white_zero':white,'RGB_pixel_mismatches':mismatch})
                            if mismatch:raise RuntimeError(('NX RGB differs',mode,j,levels,white,mismatch,int(abs(new_rgb.astype('i2')-ref_rgb).max())))
                        checks.append({'spectrum':es,'image':ei,'peak_index_yx':list(map(int,np.unravel_index(np.argmax(abs(z)),z.shape)))})
                    times={k:[] for k in ('NX_fft','NX_remap','NX_render_rgb','NX_total_rgb','K3_fft','K3_remap','K3_to_gray','K3_total_gray','K3_palette_full_rgb','K3_total_rgb')}
                    for i in range(a.rounds):
                        w=arrays[i%2];order=['NX','K3'] if i%2==0 else ['K3','NX']
                        for key in order:
                            t=time.perf_counter()
                            if key=='NX':
                                spec=ref.fft(w);u=time.perf_counter();z=ref.remap(spec,mode);v=time.perf_counter();ref.color(z);b=time.perf_counter()
                                for k,n in [('NX_fft',u-t),('NX_remap',v-u),('NX_render_rgb',b-v),('NX_total_rgb',b-t)]:times[k].append(1000*n)
                            else:
                                spec=front.full(w);u=time.perf_counter();z=fast.apply(spec,dst);v=time.perf_counter();gray.apply(z,gray8);b=time.perf_counter();_rgb=tab[gray8];c=time.perf_counter()
                                for k,n in [('K3_fft',u-t),('K3_remap',v-u),('K3_to_gray',b-v),('K3_total_gray',b-t),('K3_palette_full_rgb',c-b),('K3_total_rgb',c-t)]:times[k].append(1000*n)
                    result['modes'][mode]={'plan_ms':build_ms,'plan_bytes':fast.plan_bytes,'validation':checks,'color_checks':color_checks,'ms':times}
                    print(mode,ref.shape,{k:round(float(np.median(v)),3) for k,v in times.items()},flush=True)
                finally:fast.close()
    finally:front.close();ref.close()
    a.output.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
