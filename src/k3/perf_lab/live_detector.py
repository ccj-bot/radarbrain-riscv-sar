"""Persistent K3 detector for RGB or a versioned gray/index plane. Accepts optional rectangular local model."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
from palette_input import PaletteInput,rgb_table

class InputSlot:
    def __init__(self,hw,tensor=None):
        self.tensor=np.empty((1,3,*hw),np.float32) if tensor is None else tensor
        self.owner=None

class K3Detector:
    def __init__(self,root,model,scan_lib,prep_lib,prep_threads=2,ort_spin='default',stitch_config=None,prep_mode='fused',ep_cores=None,runtime='python',worker_period=8192):
        root=Path(root);self.prep_lib=prep_lib;self.pt=prep_threads;self.plans={}
        if prep_mode not in ('fused','rows','auto'):raise ValueError('unknown resize implementation')
        self.prep_mode=prep_mode;self.stitch=None
        sys.path[:0]=list(map(str,[root/'optimization_v5',root/'app',root/'optimization_v3/app']))
        cfg={}
        if ep_cores is not None:
            import os
            if not ep_cores or len(set(ep_cores))!=len(ep_cores) or not set(ep_cores)<=set(range(8,16)):raise ValueError('invalid K3 AI core IDs')
            cfg={'SPACEMIT_EP_INTRA_THREAD_NUM':str(len(ep_cores)),'SPACEMIT_EP_INTER_THREAD_NUM':'1','SPACEMIT_EP_INTRA_THREAD_AFFINITY':';'.join(map(str,ep_cores))}
            # Used by the video worker before its first ORT import; one EP policy per child process.
            os.environ.update(cfg)
        from fast_post import CheckedDecoder
        from infer_k3 import original_coordinates
        self._coords=original_coordinates;self.decoder=CheckedDecoder(scan_lib)
        if ort_spin not in ('default','off'):raise ValueError('unknown ORT thread pool policy')
        self.native=None;self.session=None;self.runtime=runtime
        if runtime=='python':
            import onnxruntime as ort,spacemit_ort
            o=ort.SessionOptions();o.intra_op_num_threads=len(ep_cores) if ep_cores else 8;o.inter_op_num_threads=1;o.log_severity_level=3
            if ort_spin=='off':
                for pool in ('intra_op','inter_op'):o.add_session_config_entry('session.'+pool+'.allow_spinning','0')
            ep='SpaceMITExecutionProvider'
            self.session=ort.InferenceSession(str(model),o,providers=[(ep,cfg) if cfg else ep,'CPUExecutionProvider'])
            if self.session.get_providers()[0]!=ep:raise RuntimeError('requested K3 execution provider unavailable')
            self.ep_report=self.session.get_provider_options().get(ep,{})
            if ep_cores:
                mask={int(s) for s in self.ep_report.get('SPACEMIT_EP_INTRA_THREAD_AFFINITY','').replace(';',',').split(',') if s}
                if mask!=set(ep_cores) or int(self.ep_report.get('SPACEMIT_EP_INTRA_THREAD_NUM',0))!=len(ep_cores):raise RuntimeError('requested AI core partition was not applied')
            inp=self.session.get_inputs()[0];_,ch,h,w=inp.shape;self.iname=inp.name
            outputs=self.session.get_outputs()
            if inp.type!='tensor(float)' or len(outputs)!=1 or outputs[0].type!='tensor(float)':raise ValueError('unsupported input/output type')
            osh=list(outputs[0].shape)
        elif runtime in ('native','native-bind','isolated') and ep_cores is None:
            if runtime=='isolated':
                from recycled_ort import RecycledOrt
                self.native=RecycledOrt(model,Path(prep_lib).with_name('libort_buffers.so'),period=worker_period,lead=min(128,max(4,worker_period//3)))
            else:
                from native_ort import NativeOrt
                self.native=NativeOrt(Path(prep_lib).with_name('libort_buffers.so'),model,bind=runtime=='native-bind')
            _,ch,h,w=self.native.input;osh=list(self.native.output);self.iname=None;self.ep_report={}
        else:raise ValueError('unsupported runtime/core combination')
        if ch!=3 or h>640 or w>640 or (640-h)%64 or (640-w)%64:raise ValueError('unsupported detector input')
        self.hw=(h,w);self.model_hash=hashlib.sha256(Path(model).read_bytes()).hexdigest()
        if stitch_config is not None:
            from make_rect_yolo import BASE_SHA
            cfg=json.loads(Path(stitch_config).read_text());cx=(640-w)//2
            if cfg.get('kind') not in ('constant_border_prefix','multistage_static_border') or cfg.get('source_sha256')!=BASE_SHA or cfg.get('model_sha256')!=self.model_hash or cfg.get('output_coordinates')!='original_square_640' or cfg.get('crop')!=[cx,cx+w] or h!=640:raise ValueError('wrong square-border metadata')
            lo,hi=cfg['required_live_columns']
            if not cx<=lo<hi<=cx+w:raise ValueError('invalid dynamic footprint')
            self.stitch=cfg
        ah,aw=(640,640) if self.stitch else self.hw
        if osh!=[1,13,sum((ah//s)*(aw//s) for s in (8,16,32))]:raise ValueError('output grid mismatch; a stitched square model requires its verified metadata')
    def fits(self,shape,rotation=90):
        if rotation not in (0,90,180,270) or len(shape)!=2 or min(shape)<1:return False
        h,w=shape;rw,rh=(h,w) if rotation in (90,270) else (w,h)
        ratio=min(640/rw,640/rh);nw,nh=round(rw*ratio),round(rh*ratio)
        left,top=round((640-nw)*.5-.1),round((640-nh)*.5-.1);oh,ow=self.hw
        x0=(640-ow)//2;y0=(640-oh)//2
        cx0,cx1=self.stitch['required_live_columns'] if self.stitch else (x0,x0+ow)
        return 1<=nw and 1<=nh and cx0<=left and left+nw<=cx1 and y0<=top and top+nh<=y0+oh
    def input_plan(self,image,encoding,rotation=90):
        shape=image.shape[:2];key=(shape,encoding,rotation)
        if key not in self.plans:
            if not self.fits(shape,rotation):raise ValueError('image would exceed the model’s verified active rectangle; use the original square model')
            lut=rgb_table('gray') if encoding=='rgb' else rgb_table(encoding)
            self.plans[key]=PaletteInput(self.prep_lib,shape,lut,rotation=rotation,size=640,threads=self.pt,model_hw=self.hw)
        return self.plans[key]
    def prepare(self,image,encoding,rotation=90,out=None):
        plan=self.input_plan(image,encoding,rotation)
        if isinstance(out,InputSlot):
            out.owner=plan
            out=out.tensor
        # Row reuse is particularly useful on vertical upsampling; keep it explicit until requalified on each platform.
        rh=plan.w if rotation in (90,270) else plan.h
        rows=self.prep_mode=='rows' or (self.prep_mode=='auto' and plan.has_rows and rh<320)
        x=plan.prepare_rgb(image,out,rows=rows) if encoding=='rgb' else plan.prepare(image,out,rows=rows)
        return x,plan
    def new_tensor(self):
        if self.runtime=='isolated':return self.native.new_input()
        return np.empty((1,3,*self.hw),np.float32)
    def new_slot(self):return InputSlot(self.hw,self.new_tensor())
    def detect(self,x,plan,*,return_raw=False):
        # Output polygons are in the original, unrotated source raster.
        t=time.perf_counter();raw=self.native.run(x) if self.native is not None else self.session.run(None,{self.iname:x})[0];m=time.perf_counter()
        ds=self.decoder(raw);boxes=[]
        ratio,left,top=plan.geometry
        if self.stitch:left+=plan.offsets[0];top+=plan.offsets[1]
        for d in ds:
            p=self._coords(d['polygon_input'],(ratio,left,top),(plan.w,plan.h),plan.rotation)
            boxes.append({'class':d['class_name'],'score':d['confidence'],'xyxy':np.r_[p.min(0),p.max(0)].tolist()})
        timing=((m-t)*1000,(time.perf_counter()-m)*1000)
        return (boxes,timing,raw.copy() if self.native is not None else raw) if return_raw else (boxes,timing)
    def close(self):
        for p in self.plans.values():p.close()
        self.plans.clear()
        self.session=None
        if self.native is not None:self.native.close();self.native=None
