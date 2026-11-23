"""Read an instrumented host timeline from the existing K3 offline pipeline.

Run in the installed perf_lab environment; the sole probe is process-local, after
the original 'end=monotonic()'. No algorithm, binary, driver or model is changed.
"""
import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import time
from nx_pipeline import NxPipeline
from replay_k3 import Detectors,NxSingleFrame

def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(a):
    orig=NxPipeline.submit;src=textwrap.dedent(inspect.getsource(orig))
    anchor='        end=monotonic()'
    if src.count(anchor)!=1:raise RuntimeError('unexpected pipeline revision: not attaching probe')
    env={};exec(compile(src.replace(anchor,anchor+'\n        self._fig_observer(index,slot,(t,u,v,w,g,h,b,end))'),'<frame_timing_observer>','exec'),orig.__globals__,env)
    NxPipeline.submit=env['submit']
    stamps={};due={};done={}
    try:
        with ExitStack() as st:
            nx=NxSingleFrame(st,a.data,a.libs,1.,.03,4,'spline-cell',16)
            models=Detectors(st,a.root,a.libs,a.model);route,det=models.select(nx.remap.shape)
            if len(nx.files)!=2:raise ValueError('expected two historical files')
            def receive(i,boxes,timing,meta):done[i]=(meta[0].name,len(boxes))
            pipe=NxPipeline(nx,det,route,90,'nx-jet15000-white0',receive,a.libs,engine='energy32',slots=3,footprint='rvv',threads=4,predict=a.predict,policy='block')
            def observe(i,slot,t):stamps[i]=(slot,t)
            pipe._fig_observer=observe
            st.callback(pipe.close)
            def submit(i):
                f=nx.files[i%2];return pipe.submit(i,f,lambda:nx.read(f),arrival=due.get(i))
            for i in range(-8,0):submit(i)
            until=time.monotonic()+20
            while len(done)!=8:
                pipe._check()
                if time.monotonic()>until:raise TimeoutError('warmup')
                time.sleep(.003)
            zero=time.monotonic()
            for i in range(a.frames):
                due[i]=zero+i/30;delay=due[i]-time.monotonic()
                if delay>0:time.sleep(delay)
                if not submit(i):raise RuntimeError('frame rejected')
            result=pipe.close()
            if set(range(a.frames))-done.keys():raise RuntimeError('missing frame')
            records=[]
            names='read_start read_end fft_end remap_end gray_start tensor_ready detect_start detect_end'.split()
            for i in range(a.frames):
                slot,t=stamps[i]
                assert all(l<=r for l,r in zip(t,t[1:]))
                records.append(dict(i=i,slot=slot,input=done[i][0],box_count=done[i][1],due_ms=(due[i]-zero)*1000,
                    **{n:round((v-zero)*1000,6) for n,v in zip(names,t)}))
            return {'scope':'K3 host monotonic timestamps in actual replay; detect interval includes host caller, ORT and NMS; not silicon cycle timing',
              'rate_hz':30,'warmup':8,'frames':records,'model_sha256':det.model_hash,'source_sha256':[sha_file(x) for x in nx.files],
              'pipeline_source_sha256':sha_file(inspect.getsourcefile(orig)),'receipt':{k:result.get(k) for k in ('accepted','completed','slots','slot_bytes','stage_mode','host_layout')}}
    finally:NxPipeline.submit=orig
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','data','libs','model'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--frames',type=int,default=60);p.add_argument('--predict',action='store_true')
    a=p.parse_args();print('K3_FIGTRACE '+json.dumps(run(a),separators=(',',':')),flush=True)
