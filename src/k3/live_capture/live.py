"""K3: program AWR2243, receive complete DCA frames, image or detect them as they arrive."""
import argparse
import csv
import fcntl
import json
import os
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image
from capture import write_json
from waveform import configure,registers
from radar_stack.imaging.contract import write_contract
from nx_profile import resolve_profile


HERE=Path(__file__).resolve().parent
RELEASE=HERE.parents[2]
LIVE_ROOT=Path(os.environ.get('K3_LIVE_ROOT','/root/k3-radar-live'))
K3=Path(os.environ.get('K3_ROOT','/root/radarbrain_k3_20261108'))
DEFAULT_CFG=RELEASE/'src/acquisition/config/profiles/generated/continuous-19700101-084428-347453'


def prepare(a):
    s=a.session.resolve();s.mkdir(parents=True,exist_ok=False)
    cfg=a.radar_config
    if a.replay_session:cfg=a.replay_session/'radar_config_snapshot.cfg'
    shutil.copyfile(cfg,s/'radar_config_snapshot.cfg')
    shutil.copyfile(a.dca_config,s/'dca_config_snapshot.json')
    options=dict(chirps=a.chirps,frame_hz=a.frame_hz,pri_us=a.pri_us,samples=a.samples,
                 fs_msps=a.fs_msps,slope=a.slope)
    if a.replay_session and any(v is not None for v in options.values()):
        raise ValueError('a recorded frame cannot be reinterpreted with a different capture configuration')
    t=configure(s/'radar_config_snapshot.cfg',**options)
    if t['selected_tx_masks']!=[1]:raise ValueError('live imager requires single TX0')
    na,nr=t['chirps_per_frame'],t['adc_samples']
    write_json(s/'capture_plan.json',{'derived':{'timing_model':t,'bytes_per_chirp':nr*16,
        'physical_segment_pulses':na,'physical_segment_full_bytes':na*nr*16},
        'radar_profile_summary':{'effective_tx_sequence':[0]}})
    m=write_contract(s);src='archive-over-loopback-udp' if a.replay_session else 'DCA1000-physical'
    m['status']='live_imaging_requested';m['source']=src
    write_json(s/'imaging_input.json',m);p=resolve_profile(m,a.geometry,s/'radar_config_snapshot.cfg')
    write_json(s/'live_config.json',{'release':str(RELEASE),'source':src,'frames':a.frames,
               'mode':a.mode,'detect_every':a.detect_every,
               'expected_registers':registers(s/'radar_config_snapshot.cfg',a.frames+1),
               'replay_session':str(a.replay_session.resolve()) if a.replay_session else None})
    return s,p,src


def paths(s,n,producer):
    raw=s/'radar/raw_segments'
    frame_period=json.loads((s/'imaging_input.json').read_text())['timing']['frame_period_ms']/1000
    for i in range(n):
        f=raw/f'segment_{i}.bin'
        deadline=time.monotonic()+2*frame_period+(60 if i==0 else 10)
        while not f.is_file():
            if producer.poll() is not None:
                if f.is_file():break
                receipt=s/'capture.json'
                message=json.loads(receipt.read_text()).get('error') if receipt.is_file() else None
                raise RuntimeError(f'{message or "receiver stopped"}; {i}/{n} complete frames; see {s}/hardware.log')
            if time.monotonic()>deadline:raise TimeoutError(f'no complete frame {i} at {s}; see hardware.log')
            time.sleep(.001)
        yield f


def end_producer(proc):
    if proc.poll() is None:
        proc.terminate()
        try:proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def run(a):
    from preview_sink import PreviewSink
    from palette_input import rgb_table
    from image_adc import StandaloneImager
    from replay_k3 import NxSingleFrame,Detectors
    from nx_pipeline import NxPipeline
    rows=[];libs=RELEASE/'lib';enc='nx-jet15000-white0'
    with ExitStack() as st:
        if not a.replay_session:
            lock=st.enter_context(open('/run/lock/k3-radar-live.lock','a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        s,profile,source=prepare(a);print('SESSION',s,source,flush=True)
        capturelog=st.enter_context((s/'hardware.log').open('w'))
        frameslog=st.enter_context((s/'frames.jsonl').open('w',buffering=1))
        palette=rgb_table(enc)
        def preview(item):
            i,gray=item
            im=Image.fromarray(gray);im.putpalette(palette.tobytes(),rawmode='RGB')
            saved=s/f'frame-{i:06d}.png'
            im.save(saved,compress_level=1)
            tmp=s/'latest.tmp';os.link(saved,tmp);tmp.replace(s/'latest.png')
        sink=st.enter_context(PreviewSink(preview,'latest'))
        def wanted(i):return i==0 or (a.preview_every>0 and i%a.preview_every==0)
        def record(i,out,times,img=None):
            row={'index':i,'done_monotonic_ns':time.monotonic_ns(),**out,**times}
            rows.append(row);frameslog.write(json.dumps(row)+'\n')
            if img is not None:sink.offer((i,img))
        sampled=None
        if a.mode=='gray' or a.detect_every>1:
            im=StandaloneImager(st,s,libs,a.velocity_mps,a.spacing,4,2,a.geometry,live=True)
            if a.mode=='detect':
                from sampled_detector import SampledDetector
                detectors=Detectors(st,K3,libs,a.model);route,det=detectors.select(im.raster.shape)
                log=st.enter_context((s/'detections.jsonl').open('w',buffering=1))
                sampled=SampledDetector(st,det,im.raster,enc,a.detect_every,log)
            def process(files):
                def emit(f,raster):
                    i=int(f.stem[8:]);preview=raster.copy() if wanted(i) else None
                    state={'detection':sampled.offer(i,raster,owned=preview)} if sampled else {}
                    record(i,state,{},preview)
                im.run_live(files,emit)
                if sampled:sampled.finish()
        else:
            nx=NxSingleFrame(st,s,libs,a.velocity_mps,a.spacing,4,'spline-cell',16,a.geometry,live=True)
            detectors=Detectors(st,K3,libs,a.model);route,det=detectors.select(nx.remap.shape)
            def received(i,boxes,t,meta):record(i,{'boxes':boxes},t,meta[-1])
            pipe=NxPipeline(nx,det,route,90,enc,received,libs,engine='energy32',footprint='rvv',
                            slots=3,threads=4);st.callback(pipe.close)
            # Move lazy provider setup before the producer starts. This tensor has
            # no source ID and its outputs are never published as detections.
            warm=det.new_tensor();warm.fill(0)
            for _ in range(2):det.detect(warm,pipe.plan)
            read=nx.reader(True)
            def process(files):
                for i,f in enumerate(files):pipe.submit(i,f,lambda f=f:read(f),preview=wanted(i))
                pipe.close()
        proc=subprocess.Popen(['stdbuf','-oL','-eL',sys.executable,'-u',str(HERE/'capture.py'),str(s)],
                              cwd=s,stdout=capturelog,stderr=subprocess.STDOUT,start_new_session=True)
        st.callback(end_producer,proc)
        process(paths(s,a.frames,proc))
        if proc.wait(timeout=30) or len(rows)!=a.frames:raise RuntimeError('incomplete capture; see hardware.log')
        sink.close()
        with (s/'radar/radar_segments.csv').open() as f:segments=list(csv.DictReader(f))
        ns=lambda r,key:int(r[key])
        lags=[(ns(r,'done_monotonic_ns')-ns(seg,'last_receive_monotonic_ns'))/1e6 for r,seg in zip(rows,segments)]
        def rate(x):return (len(x)-1)*1e9/(x[-1]-x[0]) if len(x)>1 and x[-1]>x[0] else None
        box_rows=sampled.rows if sampled else rows
        report={'source':source,'mode':a.mode,'result_kind':'gray' if a.mode=='gray' or sampled else 'detection',
                'completed_frames':len(rows),'profile':profile.report(),
                'spacing_m':a.spacing,'assumed_velocity_mps':a.velocity_mps,
                'input_fps':rate([ns(r,'last_receive_monotonic_ns') for r in segments]),
                'result_fps':rate([r['done_monotonic_ns'] for r in rows]),
                'last_packet_to_result_ms_p50_p95':np.percentile(lags,[50,95]).tolist(),
                'frames_with_boxes':sum(bool(r['boxes']) for r in box_rows) if a.mode=='detect' else None,
                'preview':dict(sink.count),'quality':json.loads((s/'radar/radar_quality_summary.json').read_text())}
        if a.mode=='detect':
            if sampled:
                lags_detection=[(r['done_monotonic_ns']-ns(segments[r['index']],'last_receive_monotonic_ns'))/1e6 for r in box_rows]
                report['detection']={'every':a.detect_every,'eligible':len(range(0,a.frames,a.detect_every)),
                    'completed':len(box_rows),'skipped_busy':sampled.busy_skips,
                    'result_fps':rate([r['done_monotonic_ns'] for r in box_rows]),
                    'last_packet_to_result_ms_p50_p95':np.percentile(lags_detection,[50,95]).tolist()}
            stages=('prepare_ms','network_ms','decode_ms') if sampled else ('read_ms','fft_ms','remap_ms','gray_tensor_ms','network_ms','decode_ms')
            report.update(model_sha256=det.model_hash,route=route,stage_p50_ms={
                k:float(np.median([r[k] for r in box_rows])) for k in stages})
        write_json(s/'live_result.json',report)
        print('DONE',len(rows),'frames; last packet to result p50/p95 ms:',report['last_packet_to_result_ms_p50_p95'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=int,default=120);p.add_argument('--mode',choices=['gray','detect'],default='gray')
    p.add_argument('--detect-every',type=int,default=1,metavar='N',
                   help='detect every frame (1), or image every frame and schedule YOLO every Nth frame')
    p.add_argument('--chirps',type=int,help='chirps per physical frame (not the number of output frames)')
    p.add_argument('--frame-hz',type=float,help='frame rate; when omitted the template period is extended only if needed')
    p.add_argument('--pri-us',type=float,help='within-frame chirp period in microseconds')
    p.add_argument('--samples',type=int,help='complex ADC samples per chirp')
    p.add_argument('--fs-msps',type=float,help='ADC sample rate in MS/s')
    p.add_argument('--slope',type=float,help='positive chirp slope in MHz/us')
    p.add_argument('--session',type=Path,default=LIVE_ROOT/'sessions'/datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    p.add_argument('--velocity-mps',type=float,required=True,help='assumed preview platform speed')
    p.add_argument('--spacing',type=float,default=.03);p.add_argument('--geometry',choices=['auto','contract','nx-legacy'],default='auto')
    p.add_argument('--preview-every',type=int,default=30,help='first frame always saved')
    p.add_argument('--model',type=Path,default=LIVE_ROOT/'models/rect384.onnx')
    p.add_argument('--radar-config',type=Path,default=DEFAULT_CFG/'mmwave.cfg')
    p.add_argument('--dca-config',type=Path,default=DEFAULT_CFG/'dca1000.json')
    p.add_argument('--replay-session',type=Path,help='test only: send archived ADC via loopback; no hardware commands')
    a=p.parse_args()
    if not 1<=a.frames<=65534 or not a.velocity_mps>0 or a.preview_every<0:p.error('invalid capture arguments')
    if a.detect_every<1 or (a.detect_every!=1 and a.mode!='detect'):p.error('--detect-every N requires N >= 1 and detect mode')
    def stop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    run(a)
