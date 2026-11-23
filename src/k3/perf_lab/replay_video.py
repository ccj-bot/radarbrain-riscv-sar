"""Offline H.264 file -> installed FFmpeg decoder -> source RGB -> K3 YOLO -> source-coordinate boxes."""
import argparse,hashlib,json,multiprocessing as mp,queue,sys,threading,time,traceback
from collections import Counter
from contextlib import ExitStack
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import numpy as np
from video_source import VideoFrames,probe_video

def sig(a):return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def worker(j,request,result,a,shm_names,shape,cores):
    try:
        from frame_stream import DetectorStream,Work
        from live_detector import K3Detector
        from temporal_input import TemporalInput
        with ExitStack() as st:
            det=K3Detector(a.root,a.model,a.libs/'libscan.so',a.libs/'libpalette.so',a.prep_threads,'off',prep_mode='auto',ep_cores=cores)
            st.callback(det.close);pp=det.input_plan(np.broadcast_to(np.uint8(0),a.raster_hw),'rgb',90);table=None
            if a.video_table:
                from yuv_lookup import VideoColorTable
                table=VideoColorTable(a.video_table,a.video_meta)
            buf=[]
            for name in shm_names:
                sm=SharedMemory(name,create=False);st.callback(sm.close);buf.append(np.ndarray(shape,'u1',buffer=sm.buf))
            class Audit:
                def detect(self,x,p):
                    boxes,t,raw=det.detect(x,p,return_raw=True);self.raw=sig(raw) if self.active else None
                    return boxes,t
            net=Audit();net.active=False;net.raw=None
            # The decision to audit belongs to a work item, not a mutable shared per-producer flag.
            class PerFrame:
                def __init__(self,on):self.active=on
                def detect(self,x,p):net.active=self.active;return net.detect(x,p)
            def receive(i,boxes,meas,meta):
                slot,rg,tx,audit,due,read_ms=meta
                result.put(('frame',j,{'index':i,'slot':slot,'read_payload_ms':read_ms,**meas,'raw_sha256':net.raw,'rgb_sha256':None if table else rg,'yuv_sha256':rg if table else None,'tensor_sha256':tx,
                                       'boxes':boxes,'audited':audit,'source_request_to_boxes_and_audit_ms':1000*(time.monotonic()-due)}))
            scratch=pp.new_buffer();sample=np.zeros((*a.raster_hw,3),'u1')
            det.prepare(sample,'rgb',90,scratch)
            for _ in range(5):det.detect(scratch,pp)
            with DetectorStream(receive,slots=a.slots if a.workers==1 else (a.slots+1)//2,policy='block') as stream:
                result.put(('ready',j,{'model_sha256':det.model_hash,'hw':det.hw,'requested_cores':cores,'prep':a.prep,'encoding':'yuv420p' if table else 'rgb24'}))
                while True:
                    item=request.get()
                    if item is None:break
                    i,slot,due,read_ms=item
                    def prepare(cache,i=i,slot=slot,due=due,read_ms=read_ms):
                        rgb=buf[slot]
                        if table:
                            if 'input' not in cache:cache['input']=pp.new_buffer()
                            x,p=table.prepare(pp,rgb,cache['input']),pp
                        elif a.prep=='tiles':
                            if 'tile' not in cache:cache['tile']=TemporalInput(pp,'rgb');st.callback(cache['tile'].close)
                            x=cache['tile'].prepare(rgb);p=pp
                        else:
                            if 'input' not in cache:cache['input']=det.new_slot()
                            x,p=det.prepare(rgb,'rgb',90,cache['input'])
                        audit=bool(a.audit_every and i%a.audit_every==0)
                        return Work(PerFrame(audit),x,p,(slot,sig(rgb) if audit else None,sig(x) if audit else None,audit,due,read_ms))
                    stream.submit(i,prepare,arrival=due)
            result.put(('done',j,dict(stream.count)));del buf
    except BaseException:result.put(('error',j,traceback.format_exc()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('video','model','libs','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('/root/radarbrain_k3_20261108'));p.add_argument('--decoder',choices=['software','stcodec'],default='software')
    p.add_argument('--workers',type=int,choices=[1,2],default=1);p.add_argument('--slots',type=int,default=4);p.add_argument('--prep',choices=['full','tiles'],default='full')
    p.add_argument('--prep-threads',type=int,default=2);p.add_argument('--decode-threads',type=int,default=2);p.add_argument('--audit-every',type=int,default=0)
    p.add_argument('--limit',type=int,default=0,help='zero for the complete video');p.add_argument('--video-table',type=Path,help='calibrated YUV420p converter; single-plane Y is insufficient');a=p.parse_args()
    if a.output.exists() or a.slots<a.workers or a.slots>16 or a.limit<0 or a.audit_every<0 or a.prep_threads<1:raise ValueError('invalid credits, limit or destination')
    for k in ('video','model','root','libs','output'):setattr(a,k,getattr(a,k).resolve())
    if a.video_table:
        if a.prep!='full':raise ValueError('YUV footprint is a different preprocessing backend than RGB temporal tiles')
        a.video_table=a.video_table.resolve(strict=True)
    t0=time.monotonic();meta=probe_video(a.video);a.video_meta=meta;a.raster_hw=(int(meta['height']),int(meta['width']))
    shape=(a.raster_hw[0]*3//2,a.raster_hw[1]) if a.video_table else (*a.raster_hw,3);ctx=mp.get_context('spawn')
    shared=[];arrays=[];procs=[];req=[];ret=ctx.Queue();ready=[];rows={};completed={};sent=0;err=[];first=None
    def next_event(timeout=60):
        try:tag,j,val=ret.get(timeout=timeout)
        except queue.Empty:raise RuntimeError('video worker did not respond; exit codes '+str([x.exitcode for x in procs]))
        if tag=='error':raise RuntimeError('video worker %d: %s'%(j,val))
        return tag,j,val
    try:
        for i in range(a.slots):
            sm=SharedMemory(create=True,size=int(np.prod(shape)));shared.append(sm);arrays.append(np.ndarray(shape,'u1',buffer=sm.buf))
        for j in range(a.workers):
            q=ctx.Queue();req.append(q);cores=None if a.workers==1 else list(range(8+4*j,12+4*j))
            proc=ctx.Process(target=worker,args=(j,q,ret,a,[s.name for s in shared],shape,cores));proc.start();procs.append(proc)
        while len(ready)<len(procs):
            tag,j,val=next_event()
            if tag!='ready':raise RuntimeError('unexpected initialization event')
            ready.append(val)
        # Credits cover the entire path, from decoding into RGB to its detector callback. Results can finish out of order.
        free=queue.Queue()
        for i in range(a.slots):free.put(i)
        def collect():
            nonlocal first
            try:
                while len(completed)<len(procs):
                    tag,j,v=next_event()
                    if tag=='done':completed[j]=v;continue
                    if tag!='frame' or v['index'] in rows:raise RuntimeError('invalid or duplicate frame')
                    first=first or time.monotonic();i=v['index'];slot=v.pop('slot');v['worker']=j;rows[i]=v;free.put(slot)
            except BaseException as e:err.append(e);free.put(None)
        receiver=threading.Thread(target=collect,daemon=True);receiver.start();begin=time.monotonic();dec_cmd=None
        try:
            with VideoFrames(a.video,meta,a.decoder,a.decode_threads,pixel_format='yuv420p' if a.video_table else 'rgb24') as video:
                dec_cmd=video.cmd
                while not a.limit or sent<a.limit:
                    slot=free.get(timeout=70)
                    if err:raise err[0]
                    due=time.monotonic()
                    if not video.read(arrays[slot]):free.put(slot);break
                    read_ms=1000*(time.monotonic()-due);req[sent%a.workers].put((sent,slot,due,read_ms));sent+=1
            for q in req:q.put(None)
            receiver.join(75)
            if receiver.is_alive():raise TimeoutError('workers failed to drain')
            if err:raise err[0]
            end=time.monotonic()
        finally:
            for q in req:q.put(None)
        if set(rows)!=set(range(sent)) or not sent:raise RuntimeError('missing or extraneous decoded frames')
        if not a.limit and meta.get('nb_frames') not in (None,'N/A') and sent!=int(meta['nb_frames']):raise RuntimeError('decoder frame count differs from container metadata')
        ordered=[rows[i] for i in range(sent)];ms=[r['source_request_to_boxes_and_audit_ms'] for r in ordered]
        report={'source_file':a.video.name,'source_sha256':hashlib.sha256(a.video.read_bytes()).hexdigest(),'stream_meta':meta,'workers':ready,'slots':a.slots,'decoder':a.decoder,
                'ffmpeg_command':dec_cmd,'audit_every':a.audit_every,'prep':a.prep,'transport':'yuv420p' if a.video_table else 'rgb24','color_table_sha256':hashlib.sha256(a.video_table.read_bytes()).hexdigest() if a.video_table else None,
                'completed':sent,'requested_limit':a.limit,'worker_counts':completed,'wall_s_from_decoder_through_drain':end-begin,
                'offline_fps':sent/(end-begin),'command_to_first_result_ms':(first-t0)*1000,'request_to_boxes_and_audit_p50_p95_p99_ms':list(map(float,np.percentile(ms,[50,95,99]))),
                'rows':ordered,'scope':'local compressed video, unpaced; includes decoder open, pipe transfers, preprocessing, network, result transfer and drain. Warm model creation separately in first-result latency. One YOLO evaluation per decoded frame; output in source order.'}
        a.output.write_text(json.dumps(report,ensure_ascii=False,separators=(',',':')),encoding='utf8')
        print(a.video.name,a.decoder,a.workers,a.prep,sent,round(report['offline_fps'],2),report['request_to_boxes_and_audit_p50_p95_p99_ms'],flush=True)
    finally:
        for q in req:q.put(None)
        for proc in procs:
            proc.join(4)
            if proc.is_alive():proc.terminate();proc.join()
        for q in req+[ret]:q.close();q.join_thread()
        arrays.clear()
        for s in shared:s.close();s.unlink()
if __name__=='__main__':main()
