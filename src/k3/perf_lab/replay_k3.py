"""Run the existing K3 detector on source RGB, an explicitly identified Gray8 stream, or completed NX ADC files.
Each input triggers inference. The optional display uses the same gray/intensity result as the detector.
"""
import argparse,collections,json,os,re,stat,time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from PIL import Image
from live_detector import K3Detector
from palette_input import DisplayPalette,rgb_table
from make_rect_yolo import BASE_SHA
from frame_stream import DetectorStream,Work
from preview_sink import PreviewSink
from preview_png import write_preview

ENCODINGS=('rgb','fpga-cusjet-v1.1','nx-jet-white0','nx-jet','nx-jet15000-white0','nx-jet15000','gray')

class Detectors:
    """Load the requested fast model on demand. Fall back on geometry, never crop data to make it fit."""
    def __init__(self,stack,root,libs,fast=None,stitch=None,rotation=90,prep='auto',runtime='python',worker_period=8192):
        self.stack=stack;self.root=root;self.libs=libs;self.rotation=rotation;self.prep=prep;self.worker_period=worker_period
        self.files={'square':root/'optimization_v4/models/yolo11_int8_percentile.onnx'};self.models={};self.stitch=stitch;self.runtime=runtime
        if fast:self.files['fast']=fast
    def _load(self,k):
        if k not in self.models:
            m=K3Detector(self.root,self.files[k],self.libs/'libscan.so',self.libs/'libpalette.so',2,'off',self.stitch if k=='fast' else None,self.prep,runtime=self.runtime,worker_period=self.worker_period)
            self.stack.callback(m.close)
            if k=='square' and m.model_hash!=BASE_SHA:raise ValueError('original square model hash is not the project baseline')
            self.models[k]=m
        return self.models[k]
    def select(self,shape):
        if 'fast' in self.files:
            m=self._load('fast')
            if m.fits(shape,self.rotation):return 'fast',m
        m=self._load('square')
        if not m.fits(shape,self.rotation):raise ValueError('empty content after resize')
        return 'square',m

class NxSingleFrame:
    """Own the math plans for exactly one independently timed physical frame at a time."""
    def __init__(self,stack,data,libs,velocity,spacing,threads,mode,az_tile=0,geometry='auto',fft_threads=None,fft_layout='rows',*,live=False):
        from nx_cpu import NxFront,NxRemap
        from nx_profile import resolve_profile
        self.meta=m=json.loads((data/'imaging_input.json').read_text())
        self.profile=p=resolve_profile(m,geometry,data/'radar_config_snapshot.cfg')
        na,nr=self.na,self.nr=p.chirps,p.samples
        self.raw=(data/m['raw_directory']).resolve()
        if not self.raw.is_relative_to(data.resolve()):raise ValueError('raw directory outside input session')
        self.files=sorted((p for p in self.raw.glob('segment_*.bin') if re.fullmatch(r'segment_[0-9]+\.bin',p.name)),key=lambda p:int(p.stem.split('_')[-1]))
        self.fft_threads=threads if fft_threads is None else fft_threads
        self.front=NxFront(libs/'libnx_front.so',na,nr,self.fft_threads,az_tile=az_tile);stack.callback(self.front.close)
        if not self.files and (not live or fft_layout=='auto'):raise ValueError('no completed ADC frames; live startup requires a named FFT layout')
        self.fft_selection=self.front.select_layout(fft_layout,self.read(self.files[0]) if fft_layout=='auto' else None)
        axes=(p.range_span_m,p.wavelength_m) if p.geometry=='contract' else None
        self.remap=NxRemap(libs/'libnx_remap.so',na,nr,velocity,p.prf_hz,spacing,threads,mode,physical_axes=axes);stack.callback(self.remap.close)
        sh=self.remap.shape;self.image=None;self.gray=None;self.libs=libs;self.threads=threads
        self.active_gray=None;self.raster=None;self.geometry_plane=np.broadcast_to(np.uint8(0),sh);self.views={};self.stack=stack
    def read(self,path):
        if path.is_symlink() or path.stat().st_size!=self.na*self.nr*16:raise ValueError('invalid completed physical frame: '+path.name)
        return np.fromfile(path,'<i2').reshape(self.na,self.nr,8)
    def reader(self,reuse=False):
        """One borrowed ADC arena for a serial imaging worker. Every arrival reopens and reads its actual file."""
        if not reuse:return self.read
        words=np.empty((self.na,self.nr,8),'<i2');view=memoryview(words).cast('B')
        def read_into(path):
            fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
            with os.fdopen(fd,'rb',buffering=0) as src:
                st=os.fstat(src.fileno())
                if not stat.S_ISREG(st.st_mode) or st.st_size!=view.nbytes:raise ValueError('incomplete physical frame: '+path.name)
                at=0
                while at<view.nbytes:
                    read=src.readinto(view[at:])
                    if not read:raise EOFError('short physical frame: '+path.name)
                    at+=read
                after=os.fstat(src.fileno())
                if (st.st_size,st.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('source changed while reading: '+path.name)
            return words
        return read_into
    def tensor(self,path,det,rotation,encoding,slot,need_display):
        from fan_tensor import FanTensor
        if self.image is None:
            from intensity_gray import GrayRenderer
            self.image=np.empty((1,self.remap.active),'D')
            self.gray=GrayRenderer(self.libs/'libintensity.so',self.image.shape,self.threads,flip_y=False);self.stack.callback(self.gray.close)
        t=time.monotonic();words=self.read(path);q=time.monotonic();s=self.front.complete(words);self.remap.compact(s,self.image);u=time.monotonic()
        plan=det.input_plan(self.geometry_plane,encoding,rotation)
        if need_display:
            if self.raster is None:self.raster=np.empty(self.remap.shape,'u1');self.active_gray=np.empty(self.image.shape,'u1')
            self.gray.apply(self.image,self.active_gray,power=True);self.remap.scatter_gray(self.active_gray,self.raster)
            z=time.monotonic();x,plan=det.prepare(self.raster,encoding,rotation,slot);v=time.monotonic()
            self.last_ms={'read':1000*(q-t),'imaging':1000*(u-q),'gray':1000*(z-u),'tensor':1000*(v-z)}
            return x,plan,self.raster
        if plan not in self.views:
            self.views[plan]=FanTensor(self.remap,plan,self.gray);self.stack.callback(self.views[plan].close)
        slot.owner=plan
        x=self.views[plan].prepare(self.image,slot.tensor);self.last_ms={'read':1000*(q-t),'imaging':1000*(u-q),'gray':0.,'tensor':1000*(time.monotonic()-u)}
        return x,plan,None

def source_image(path,enc):
    with Image.open(path) as f:
        if enc=='rgb':
            if f.mode in ('1','L','I','F','I;16'):raise ValueError('a single-plane input needs an explicit palette/encoding: '+path.name)
            return np.asarray(f.convert('RGB')).copy()
        if f.mode=='L':return np.asarray(f).copy()
        if f.mode=='RGB':
            z=np.asarray(f)
            if np.all(z==z[...,:1]):return z[...,0].copy()
        raise ValueError('a declared Gray8/index input must be a single 8-bit plane or three identical channels: '+path.name)

def main():
    entry=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/root/radarbrain_k3_20261108'));p.add_argument('--libs',type=Path,required=True)
    grp=p.add_mutually_exclusive_group(required=True);grp.add_argument('--images',type=Path);grp.add_argument('--nx-session',type=Path)
    p.add_argument('--encoding',choices=ENCODINGS);p.add_argument('--fast-model',type=Path);p.add_argument('--stitch-config',type=Path)
    p.add_argument('--velocity-mps',type=float);p.add_argument('--grid-spacing-m',type=float,default=.03);p.add_argument('--interp',choices=['spline','spline-cell','spline-speed','bilinear'],default='spline-cell')
    p.add_argument('--geometry',choices=['auto','contract','nx-legacy'],default='auto',help='ADC only: preserve the archived preview or derive axes from the capture waveform')
    p.add_argument('--fft-threads',type=int,choices=range(1,9),help='X100 workers for the FFT only; defaults to the imaging worker budget')
    p.add_argument('--fft-layout',choices=['rows','packed','auto'],default='rows',help='packed and auto require a nonzero --az-tile')
    p.add_argument('--rotation',type=int,choices=[0,90,180,270],default=90);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--runtime',choices=['python','native','native-bind','isolated'],default='python',help='native modes need build_native_ort.sh; isolated replaces the private EP worker at a bounded number of requests')
    p.add_argument('--worker-period',type=int,default=8192)
    p.add_argument('--preview-format',choices=['rgb','indexed','indexed-raw','gray'],default='rgb');p.add_argument('--png-level',type=int,choices=range(10),default=6)
    p.add_argument('--preview-size',choices=['source','model'],default='source')
    p.add_argument('--png-backend',choices=['pillow','libdeflate','parallel-zlib'],default='pillow')
    p.add_argument('--png-filter',choices=['none','sub','up'],default='none');p.add_argument('--png-workers',type=int,choices=range(1,9),default=2)
    p.add_argument('--adc-buffer',choices=['allocate','reuse'],default='allocate')
    p.add_argument('--stage-mode',choices=['three','two'],default='three');p.add_argument('--host-layout',choices=['shared','4-3-1','5-2-1','6-1-1'],default='shared')
    p.add_argument('--slots',type=int,default=3,help='bounded prepared tensor slots; offline replay waits and keeps every supplied frame')
    p.add_argument('--display-every',type=int,default=0,help='save one annotated RGB preview every N frames (zero: just emit boxes)')
    p.add_argument('--display-policy',choices=['all','latest'],default='all',help='keep all requested preview files, or replace pending previews when the display writer is slower than inference')
    p.add_argument('--nx-engine',choices=['classic','paired','energy','energy32','deferred'],default='classic',help='overlap original-grid spline imaging, gray and detection; deferred tests current-cell bounds before evaluating powers')
    p.add_argument('--footprint',choices=['scalar','spans','rvv','rvv-static'],default='scalar',help='detector footprint implementation for the staged NX path')
    p.add_argument('--az-tile',type=int,choices=[0,4,8,16,32,64],default=0,help='adjacent range columns per batched azimuth FFT; zero keeps the original plan')
    p.add_argument('--fresh-proposal',action='store_true',help='after a scene change, propose an adaptive bin from fresh samples; accept only if all current powers prove it')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() or a.display_every<0 or a.threads<1 or a.slots<1 or (a.stitch_config and not a.fast_model):raise ValueError('invalid destination, model metadata or rendering options')
    if a.nx_session and (a.velocity_mps is None or not np.isfinite(a.velocity_mps) or a.velocity_mps<=0):raise ValueError('NX fan needs an explicit positive scenario velocity; it cannot be inferred from these files')
    enc=a.encoding or ('nx-jet15000-white0' if a.nx_session else 'rgb')
    if a.nx_session and enc=='rgb':raise ValueError('NX produces a gray plane; select its display palette')
    if enc=='rgb' and a.preview_format in ('indexed-raw','gray'):raise ValueError('stored RGB has no known single-channel source')
    if a.preview_size=='model' and (a.nx_engine=='classic' or a.preview_format not in ('rgb','indexed')):raise ValueError('model-size preview reuses the RGB tensor of a staged ADC pipeline')
    if a.nx_engine!='classic' and (not a.nx_session or a.interp!='spline-cell'):raise ValueError('the three-stage path requires an NX session and fixed spline-cell interpolation')
    if a.footprint!='scalar' and a.nx_engine=='classic':raise ValueError('select a three-stage NX engine for this footprint')
    if a.fresh_proposal and a.nx_engine=='classic':raise ValueError('the fresh proposal needs a three-stage NX engine')
    if (a.adc_buffer!='allocate' or a.stage_mode!='three' or a.host_layout!='shared') and a.nx_engine=='classic':raise ValueError('ADC buffer and placement options require a staged ADC engine')
    from cpu_placement import settings
    _,image_threads,_=settings(a.host_layout,a.threads)
    with ExitStack() as stack:
        detectors=Detectors(stack,a.root,a.libs,a.fast_model,a.stitch_config,a.rotation,runtime=a.runtime,worker_period=a.worker_period);nx=None
        if a.nx_session:
            if a.host_layout!='shared' and a.fft_threads and a.fft_threads>image_threads:
                raise ValueError('FFT worker count exceeds the selected imaging CPU set')
            nx=NxSingleFrame(stack,a.nx_session,a.libs,a.velocity_mps,a.grid_spacing_m,image_threads,a.interp,a.az_tile,a.geometry,a.fft_threads,a.fft_layout);files=nx.files
        elif a.images.is_dir():files=sorted(f for f in a.images.iterdir() if f.is_file() and f.suffix.lower() in ('.png','.bmp','.jpg','.jpeg','.tif','.tiff'))
        else:files=[a.images]
        if not files:raise ValueError('no completed inputs')
        a.output.mkdir(parents=True);counts=collections.Counter();labels=collections.Counter()
        display=None
        if a.display_every and enc!='rgb':display=DisplayPalette(a.libs/'libpalette.so',rgb_table(enc),a.threads)
        first_result=None;display_stats={}
        with ExitStack() as sinks:
            log=sinks.enter_context((a.output/'frames.jsonl').open('x',encoding='utf8'))
            writer=None
            if a.display_every:
                encoder=None
                if a.png_backend!='pillow':
                    from fast_png import FastPNG
                    encoder=sinks.enter_context(FastPNG(a.png_backend,a.png_level,a.png_filter,a.png_workers))
                preview_log=sinks.enter_context((a.output/'previews.jsonl').open('x',encoding='utf8'))
                def save(item):
                    i,name,source,boxes,shape=item
                    if a.preview_size=='model':
                        sy,sx=source.shape[0]/shape[0],source.shape[1]/shape[1]
                        boxes=[dict(b,xyxy=[v*s for v,s in zip(b['xyxy'],(sx,sy,sx,sy))]) for b in boxes]
                    t=time.monotonic();record=write_preview(a.output/name,source,boxes,display=display,form=a.preview_format,level=a.png_level,encoder=encoder)
                    preview_log.write(json.dumps({'index':i,'saved':name,'preview_hw':list(source.shape[:2]),**record,'write_ms':1000*(time.monotonic()-t)},ensure_ascii=False)+'\n')
                writer=sinks.enter_context(PreviewSink(save,a.display_policy))
            def receive(i,boxes,timing,meta):
                nonlocal first_result
                if first_result is None:first_result=time.monotonic()-entry
                f,shape,key,model_sha,source=meta
                rec={'index':i,'input':f.name,'raster_hw':list(shape),'encoding':enc,'model_sha256':model_sha,'model_route':key,'boxes_source_xyxy':boxes,**timing}
                if source is not None:
                    name=f'{i:06d}_{f.stem}.png';writer.offer((i,name,source,boxes,shape));rec['preview_requested']=name
                counts[key]+=1;labels.update(box['class'] for box in boxes);log.write(json.dumps(rec,ensure_ascii=False)+'\n')
            if a.nx_engine!='classic':
                from nx_pipeline import NxPipeline
                key,det=detectors.select(nx.remap.shape)
                read=nx.reader(a.adc_buffer=='reuse')
                with NxPipeline(nx,det,key,a.rotation,enc,receive,a.libs,engine=a.nx_engine,slots=a.slots,threads=a.threads,footprint=a.footprint,predict=a.fresh_proposal,stage_mode=a.stage_mode,cpu_layout=a.host_layout) as stream:
                    for i,f in enumerate(files):
                        stream.submit(i,f,lambda f=f:read(f),preview=a.display_every>0 and i%a.display_every==0,preview_size=a.preview_size)
                stream_stats=stream.close()
            else:
                with DetectorStream(receive,a.slots,'block') as stream:
                    for i,f in enumerate(files):
                        def prepare(buffers,i=i,f=f):
                            preview=a.display_every>0 and i%a.display_every==0
                            source=None if nx else source_image(f,enc);shape=nx.remap.shape if nx else source.shape[:2]
                            key,det=detectors.select(shape)
                            if key not in buffers:buffers[key]=det.new_slot()
                            slot=buffers[key]
                            if nx:
                                x,plan,source=nx.tensor(f,det,a.rotation,enc,slot,preview)
                                if preview:source=source.copy() # the producer's single gray raster is reused on the next frame
                            else:x,plan=det.prepare(source,enc,a.rotation,slot)
                            return Work(det,x,plan,(f,shape,key,det.model_hash,source if preview else None))
                        stream.submit(i,prepare)
                stream_stats={**stream.count,'max_pending':stream.max_ready,'slots':a.slots,'policy':'block'}
        if writer:display_stats={**writer.count,'policy':a.display_policy}
        run={'source':nx.meta.get('k3_test_provenance','independent ADC frame files') if nx else 'stored images','frames':len(files),'model_routes':dict(counts),'candidate_counts':dict(labels),'rotation':a.rotation,'encoding':enc,'display_every':a.display_every,'stream':stream_stats,
             'scope':'offline replay; cold model load may appear in the first frame; coordinates are pixels of the original oriented raster; no sensor acquisition or ground-truth accuracy claim'}
        run.update(time_from_command_main_to_first_boxes_ms=first_result*1000,time_from_command_main_through_outputs_s=time.monotonic()-entry,display=display_stats,runtime=a.runtime,preview_format=a.preview_format,preview_size=a.preview_size,png_level=a.png_level,png_backend=a.png_backend,png_filter=a.png_filter if a.png_backend!='pillow' else 'library-selected',adc_buffer=a.adc_buffer)
        if a.runtime=='isolated':run['worker_lifetime']={k:v.native.stats() for k,v in detectors.models.items()}
        if nx:run.update(scenario_velocity_mps=a.velocity_mps,spacing_m=a.grid_spacing_m,interpolation=a.interp,nx_engine=a.nx_engine,az_tile=a.az_tile,footprint=a.footprint,within_frame_prf_hz=nx.profile.prf_hz,frame_profile=nx.profile.report(),fft_threads=nx.fft_threads,fft_plan=nx.fft_selection)
        (a.output/'run.json').write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(run,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
