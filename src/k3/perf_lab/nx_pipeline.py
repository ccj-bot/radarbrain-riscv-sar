"""Bounded file/in-memory NX imaging, gray preparation and YOLO pipeline on K3."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from queue import Queue,Empty
from threading import Lock
from time import monotonic
import numpy as np
from fan_tensor import FanTensor
from intensity_gray import GrayRenderer
from nx_energy import EnergyFrame
from cpu_placement import enter_stage,settings

class NxPipeline:
    """One producer, immutable geometry and one detector. Call close() before releasing either plan.

    submit(index, label, read, ...) transfers ownership of a callable, not an input buffer.
    read() runs in the imaging worker and must return this frame's [chirps,samples,8] int16 words.
    A live adapter must retain that input until read/FFT has finished. Detector results are never reused.
    """
    def __init__(self,nx,det,route,rotation,encoding,on_result,libs,*,engine='energy',slots=3,
                 footprint='scalar',certify=True,predict=False,policy='block',threads=4,raw_audit=None,audit_when=None,stage_mode='three',cpu_layout='shared'):
        if engine not in ('energy','energy32','deferred','paired') or nx.remap.mode!='spline-cell' or slots<1 or policy not in ('block','drop_new'):raise ValueError('fixed spline-cell, positive slots and valid policy required')
        self.nx=nx;self.det=det;self.route=route;self.rotation=rotation;self.enc=encoding;self.on_result=on_result
        if stage_mode not in ('three','two') or (stage_mode=='two' and cpu_layout!='shared'):raise ValueError('two stages share one image/gray worker; use shared placement')
        masks,ni,ng=settings(cpu_layout,threads)
        if nx.threads!=ni:raise ValueError('image plan and selected CPU layout have different widths')
        self.stage_mode=stage_mode;self.cpu_layout=cpu_layout;self.workers={}
        self.engine=engine;self.policy=policy;self.audit=raw_audit;self.audit_when=audit_when;self.count=Counter();self.lock=Lock();self.err=None;self.closed=False
        self.free=Queue(slots);self.resources=ExitStack();self.frames=[];self.nslots=slots
        try:
            r=nx.remap;self.plan=det.input_plan(nx.geometry_plane,encoding,rotation);p=self.plan
            self.gray=self.resources.enter_context(GrayRenderer(libs/'libintensity.so',(1,r.active),ng,flip_y=False,certify=certify,predict=predict))
            self.fan=FanTensor(r,p,self.gray,footprint);self.resources.callback(self.fan.close)
            self.slot_bytes=0;self.active_gray=None
            for i in range(slots):
                if engine!='paired':
                    f=self.resources.enter_context(EnergyFrame(r,narrow=engine=='energy32',defer=engine=='deferred'));pw=None
                    if f.defer:f.bind(self.fan)
                else:f=np.empty((1,r.active),'D');pw=np.empty(f.shape,'f8')
                x=p._buffer(det.new_tensor());self.fan.seed_exclusive(x);self.frames.append((f,pw,x));self.free.put(i);self.slot_bytes+=f.nbytes+x.nbytes+(pw.nbytes if pw is not None else 0)
            def pool(name,mask):return self.resources.enter_context(ThreadPoolExecutor(1,thread_name_prefix='nx-'+name,initializer=enter_stage,initargs=(mask,name,self.workers,self.lock)))
            self.im=pool('image' if stage_mode=='three' else 'image_and_gray',masks[0])
            self.gr=pool('gray',masks[1]) if stage_mode=='three' else None
            self.ai=pool('detector_caller',masks[2])
        except BaseException:self.resources.close();raise
    def _check(self):
        if self.err is not None:raise RuntimeError('NX pipeline worker failed') from self.err
    def submit(self,index,label,read,*,arrival=None,preview=False,spectrum=False,preview_size='source'):
        """With spectrum=True read() must supply an owned, immutable [chirp, range] complex128 spectrum.
        For instance, keep the returned FFT buffer alive (and unchanged) through the imaging stage.
        The caller is responsible for verified phase/timing and the upstream FFT in this mode.
        """
        if self.closed:raise RuntimeError('closed pipeline')
        if preview_size not in ('source','model'):raise ValueError('invalid preview resolution')
        self._check();due=monotonic() if arrival is None else float(arrival);self.count['submitted']+=1
        try:slot=self.free.get(block=self.policy=='block')
        except Empty:self.count['incoming_dropped']+=1;return False
        try:self._check()
        except BaseException:self.free.put(slot);raise
        f,pw,x=self.frames[slot];r=self.nx.remap
        def img():
            t=monotonic();source=read();u=monotonic();spec=source if spectrum else self.nx.front.complete(source);v=monotonic()
            maximum=None
            if self.engine!='paired':f.update(spec)
            else:maximum=r.compact_power(spec,f,pw)
            return t,u,v,monotonic(),maximum
        def gray(state):
            t,u,v,w,maximum=state;g=monotonic();source=None
            if preview and preview_size=='source':
                if self.active_gray is None:self.active_gray=np.empty((1,r.active),'u1')
                if self.engine!='paired':f.gray(self.gray,self.active_gray)
                else:self.gray.apply(f,self.active_gray,power=True)
                # A preview owns this one plane until its consumer releases it; no RGB allocation here.
                source=r.scatter_gray(self.active_gray);self.plan.prepare(source,x)
            elif self.engine!='paired':f.tensor(self.fan,x)
            else:self.fan._prepare_paired(f,pw,maximum,x)
            if preview and preview_size=='model':source=self.plan.preview(x)
            return t,u,v,w,g,monotonic(),source
        def detect(prev):
            t,u,v,w,g,h,source=prev.result();b=monotonic()
            verify=self.audit is not None and (self.audit_when is None or self.audit_when(index))
            if not verify:boxes,(net,post)=self.det.detect(x,self.plan);raw=None
            else:boxes,(net,post),raw=self.det.detect(x,self.plan,return_raw=True)
            end=monotonic()
            timing=dict(read_ms=1000*(u-t),fft_ms=1000*(v-u),remap_ms=1000*(w-v),wait_for_gray_ms=1000*(g-w),
                        gray_tensor_ms=1000*(h-g),queue_ms=1000*(b-h),network_ms=net,decode_ms=post,
                        arrival_to_boxes_ms=1000*(end-due),source_to_boxes_ms=1000*(end-t))
            if verify:self.audit(index,x,raw,boxes)
            self.on_result(index,boxes,timing,(label,r.shape,self.route,self.det.model_hash,source))
            with self.lock:self.count['completed']+=1
        def done(task):
            exc=task.exception()
            if exc:
                with self.lock:
                    if self.err is None:self.err=exc
                    self.count['errors']+=1
            self.free.put(slot)
        if self.gr:
            fi=self.im.submit(img);fg=self.gr.submit(lambda:gray(fi.result()))
        else:fg=self.im.submit(lambda:gray(img()))
        fn=self.ai.submit(detect,fg);fn.add_done_callback(done)
        self.count['accepted']+=1;return True
    def close(self):
        if not self.closed:
            self.closed=True
            # Wait for accepted consumer callbacks and any audit before releasing native buffers.
            self.ai.shutdown(wait=True)
            if self.gr:self.gr.shutdown(wait=True)
            self.im.shutdown(wait=True)
            self.proof=self.gray.certification_stats();self.resources.close()
        self._check()
        if self.count['accepted']!=self.count['completed']:raise RuntimeError('accepted/completed accounting failure')
        return {**self.count,'engine':self.engine,'slots':self.nslots,'policy':self.policy,'slot_bytes':self.slot_bytes,'histogram_proof':self.proof,
                'stage_mode':self.stage_mode,'host_layout':self.cpu_layout,'workers':self.workers}
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
