"""Pace the actual user-facing NxPipeline. Re-read physical input files; audit fresh output and source IDs."""
import argparse,collections,hashlib,json,math,threading,time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from latency_stats import Latency,pct
from nx_pipeline import NxPipeline
from replay_k3 import Detectors,NxSingleFrame
from telemetry import Monitor

def sha(x):return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast('B')).hexdigest()
def main():
    p=argparse.ArgumentParser()
    for k in ('data','libs','model','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('/root/radarbrain_k3_20261108'));p.add_argument('--engine',choices=['paired','energy','energy32','deferred'],default='energy');p.add_argument('--footprint',choices=['scalar','spans','rvv','rvv-static'],default='scalar')
    p.add_argument('--slots',type=int,default=3);p.add_argument('--threads',type=int,default=4);p.add_argument('--rate',type=float,default=30);p.add_argument('--seconds',type=float,default=60)
    p.add_argument('--spacing',type=float,default=.03);p.add_argument('--preview-every',type=int,default=0);p.add_argument('--audit-every',type=int,default=97)
    p.add_argument('--az-tile',type=int,choices=[0,4,8,16,32,64],default=0)
    p.add_argument('--fft-threads',type=int,choices=range(1,9));p.add_argument('--fft-layout',choices=['rows','packed','auto'],default='rows')
    p.add_argument('--fresh-proposal',action='store_true')
    p.add_argument('--runtime',choices=['python','native','native-bind','isolated'],default='python');p.add_argument('--worker-period',type=int,default=8192)
    p.add_argument('--adc-buffer',choices=['allocate','reuse'],default='allocate');p.add_argument('--stage-mode',choices=['three','two'],default='three')
    p.add_argument('--preview-size',choices=['source','model'],default='source')
    p.add_argument('--host-layout',choices=['shared','4-3-1','5-2-1','6-1-1'],default='shared')
    p.add_argument('--memory-detail',action='store_true')
    a=p.parse_args()
    if a.output.exists() or a.seconds<=0 or a.rate<0 or a.audit_every<1 or a.preview_every<0:raise ValueError('invalid schedule')
    enc='nx-jet15000-white0';counts=collections.Counter();checked=collections.Counter();tele=[];windows=[];stop=threading.Event()
    telemetry_period=min(15.,max(1.,a.seconds/20));began=time.monotonic();lat={};seq_ref={};preview_hash={};by_kind={}
    with ExitStack() as st:
        from cpu_placement import settings
        _,ni,ng=settings(a.host_layout,a.threads)
        nx=NxSingleFrame(st,a.data,a.libs,1.,a.spacing,ni,'spline-cell');ds=Detectors(st,a.root,a.libs,a.model);route,d=ds.select(nx.remap.shape)
        read=nx.reader(a.adc_buffer=='reuse')
        inputs=len(nx.files);man=a.data/'stress_manifest.json';history=not man.exists()
        if history:
            if inputs!=2:raise ValueError('expected two archived physical frames, or a marked mixed stress session')
            kinds=['historical_control']*2
        else:
            cases=json.loads(man.read_text())['cases']
            if [v['name'] for v in cases]!=[f.name for f in nx.files] or [hashlib.sha256(f.read_bytes()).hexdigest() for f in nx.files]!=[v['sha256'] for v in cases]:raise ValueError('mixed stress session does not match manifest')
            kinds=[v['source_kind'] for v in cases]
        # Full Gray8 -> original palette -> full model output and source-coordinate boxes, independent of the tested sparse renderer.
        z=d.new_slot()
        for j,f in enumerate(nx.files):
            x,pp,gray=nx.tensor(f,d,90,enc,z,True);boxes,_,raw=d.detect(x,pp,return_raw=True);seq_ref[j]=(sha(x),sha(raw),boxes)
            if a.preview_size=='model':
                from preview_png import reference_model_pixels
                preview_hash[j]=sha(reference_model_pixels(pp,gray))
            else:preview_hash[j]=sha(gray)
        del x,pp,gray,raw,z
        nx.gray.close();nx.gray=nx.image=nx.raster=nx.active_gray=None
        if a.runtime!='python':
            d.close();ds=Detectors(st,a.root,a.libs,a.model,runtime=a.runtime,worker_period=a.worker_period);route,d=ds.select(nx.remap.shape)
        if a.az_tile or a.fft_threads or a.fft_layout!='rows':
            from nx_cpu import NxFront
            nx.fft_threads=a.fft_threads or ni
            if a.host_layout!='shared' and nx.fft_threads>ni:raise ValueError('FFT workers exceed imaging CPU set')
            nx.front.close();nx.front=NxFront(a.libs/'libnx_front.so',nx.na,nx.nr,nx.fft_threads,az_tile=a.az_tile);st.callback(nx.front.close)
            nx.fft_selection=nx.front.select_layout(a.fft_layout,nx.read(nx.files[0]) if a.fft_layout=='auto' else None)
        warm=True
        def audit(i,x,raw,boxes):
            if warm or i%inputs not in checked or i%a.audit_every==0:
                if (sha(x),sha(raw),boxes)!=seq_ref[i%inputs]:raise RuntimeError('current input, complete raw network output or boxes differ from full Gray8 reference')
                if not warm:checked[i%inputs]+=1
        def recv(i,boxes,timing,meta):
            f,shape,key,model,img=meta
            if f!=nx.files[i%inputs] or shape!=nx.remap.shape or key!=route:raise RuntimeError('frame metadata mismatch')
            if img is not None:
                if sha(img)!=preview_hash[i%inputs]:raise RuntimeError('preview does not belong to detected frame')
                if not warm:counts['full_gray_previews' if a.preview_size=='source' else 'model_rgb_previews']+=1
            if warm:return
            for k,v in timing.items():
                if k not in lat:lat[k]=Latency(a.seconds<=300)
                lat[k].append(v)
            for threshold in (1000/30,50.,1000/15,100.):
                if timing['arrival_to_boxes_ms']>threshold:counts['after_'+str(round(threshold,3))+'_ms']+=1
            kind=kinds[i%inputs]
            if kind not in by_kind:by_kind[kind]=Latency(a.seconds<=300)
            by_kind[kind].append(timing['arrival_to_boxes_ms'])
            counts['completed']+=1
        # Warm the same resources used for measurement, drain both files before the external clock starts.
        pipe=NxPipeline(nx,d,route,90,enc,recv,a.libs,engine=a.engine,slots=a.slots,footprint=a.footprint,predict=a.fresh_proposal,policy='drop_new' if a.rate else 'block',threads=a.threads,raw_audit=audit,
                        audit_when=lambda i:warm or i%inputs not in checked or i%a.audit_every==0,stage_mode=a.stage_mode,cpu_layout=a.host_layout)
        st.callback(pipe.close)
        for i in range(6):
            while not pipe.submit(i,nx.files[i%inputs],lambda i=i:read(nx.files[i%inputs])):time.sleep(.002)
        until=time.monotonic()+10
        while pipe.count['completed']!=6:
            pipe._check()
            if time.monotonic()>until:raise TimeoutError('warmup')
            time.sleep(.005)
        warm=False;mon=Monitor(a.memory_detail);begin=time.monotonic();progress=a.output.with_suffix('.progress.jsonl')
        def watch():
            last=begin;n0=0
            while not stop.wait(telemetry_period):
                now=time.monotonic();row=mon.read();row['elapsed_s']=now-begin
                if a.runtime=='isolated':row['processes']=d.native.memory()
                tele.append(row)
                if now-last>=30.:
                    n=counts['completed'];lst=lat.get('arrival_to_boxes_ms');r={'elapsed_s':now-begin,'completed':n,'interval_fps':(n-n0)/(now-last),
                        'p95_latest_ms':pct(list(lst.tail)).get('p95') if lst else None,'drops':counts['source_missed']+counts['queue_drop'],'temp_C':row['temp_C']}
                    windows.append(r)
                    with progress.open('a') as fp:fp.write(json.dumps(r)+'\n')
                    last=now;n0=n
        monitor=threading.Thread(target=watch,daemon=True);monitor.start();i=0;scheduled=math.ceil(a.rate*a.seconds) if a.rate else None
        try:
            while (i<scheduled if scheduled is not None else time.monotonic()-begin<a.seconds):
                due=begin+i/a.rate if a.rate else time.monotonic();delay=due-time.monotonic()
                if delay>0:time.sleep(delay)
                if scheduled is not None:
                    now=time.monotonic()
                    if now>=begin+a.seconds:counts['source_missed']+=scheduled-i;break
                    skip=min(int(max(0.,now-due)*a.rate),scheduled-i);i+=skip;counts['source_missed']+=skip
                    if i>=scheduled:break
                    due=begin+i/a.rate
                label=nx.files[i%inputs];preview=bool(a.preview_every and i%a.preview_every==0)
                if pipe.submit(i,label,lambda f=label:read(f),arrival=due,preview=preview,preview_size=a.preview_size):counts['accepted']+=1
                else:counts['queue_drop']+=1
                i+=1
            done=pipe.close()
        finally:stop.set();monitor.join()
        wall=time.monotonic()-begin;last=mon.read()
        if a.runtime=='isolated':last['processes']=d.native.memory()
        tele.append(last)
        if counts['completed']!=counts['accepted'] or (scheduled is not None and scheduled!=counts['completed']+counts['source_missed']+counts['queue_drop']):raise RuntimeError('source accounting mismatch')
        report={'scope':'actual NxPipeline, page-cached file read -> independent frame FFT -> full 3 cm (unless separately labeled) natural spline and current normalization -> tensor -> YOLO -> boxes. No acquisition or motion calibration. Optional preview is full Gray8 or model-resolution RGB with hash; no PNG encode.',
            'nx_data':[f.name for f in nx.files],'source_kind':kinds,'source_sha256':[hashlib.sha256(f.read_bytes()).hexdigest() for f in nx.files],'mode':'spline-cell','spacing_m':a.spacing,'scenario_velocity_mps':1.,
            'engine':a.engine,'footprint':a.footprint,'az_tile':a.az_tile,'fft_threads':nx.fft_threads,'fft_plan':nx.fft_selection,'runtime':a.runtime,'fresh_proposal':a.fresh_proposal,'slots':a.slots,'slot_bytes':done['slot_bytes'],'histogram_proof':done['histogram_proof'],'threads':a.threads,'seconds':a.seconds,'input_rate_Hz':a.rate,
            'host_layout':a.host_layout,'stage_mode':a.stage_mode,'adc_buffer':a.adc_buffer,'image_threads':ni,'gray_threads':ng,'workers':done['workers'],'preview_size':a.preview_size,
            'scheduled_frames':scheduled,'wall_s':wall,'completed_fps':counts['completed']/wall,'count':dict(counts),'model_sha256':d.model_hash,'preview_every':a.preview_every,
            'latency_ms':{k:v.stats() for k,v in lat.items()},'arrival_by_source_kind_ms':{k:{'frames':v.n,**v.stats()} for k,v in by_kind.items()},'byte_audit':{'every':a.audit_every,'by_source':dict(checked),'hashes':[{'tensor':x[0],'raw':x[1],'detections':len(x[2]),'preview':preview_hash[i]} for i,x in seq_ref.items()]},
            'setup_including_reference_and_warmup_s':begin-began,'telemetry':tele,'windows':windows}
        if a.runtime=='isolated':report['worker_lifetime']=d.native.stats()
    a.output.write_text(json.dumps(report,indent=2));print(a.output.name,report['count'],round(report['completed_fps'],3),report['latency_ms']['arrival_to_boxes_ms'],flush=True)
if __name__=='__main__':main()
