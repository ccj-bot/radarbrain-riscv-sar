"""One bounded hardware capture (or explicitly labelled local UDP replay) for live.py."""
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import time

from radar_stack.protocol.dca1000 import (configure_dca_capture, probe_dca, reset_dca_target,
                                          start_dca_stream, stop_dca_stream)
from waveform import KEYS


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(path)


def send_archive(files, frames, frame_bytes, hz, port):
    # Only for testing the actual UDP receiver; never send replay data to the radar NIC.
    source = [f.read_bytes() for f in files]
    if not source or any(len(x)!=frame_bytes for x in source):
        raise ValueError('replay needs full ADC frames of the selected geometry')
    data = b''.join(source)
    total = frames*frame_bytes
    count = seq = 0
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        s.bind(('127.0.0.1',0));s.connect(('127.0.0.1',port))
        start = time.monotonic()
        while count<total:
            off=count%len(data);chunk=data[off:off+1456]
            if len(chunk)<1456:chunk+=data[:1456-len(chunk)]
            s.send(struct.pack('<I',seq+1)+count.to_bytes(6,'little')+chunk)
            count+=1456;seq+=1
            if seq%24==0:
                delay=start+count/(hz*frame_bytes)-time.monotonic()
                if delay>0:time.sleep(delay)


def radar_library(path):
    lib=ctypes.CDLL(str(path))
    for key,args in [('init',[ctypes.c_char_p]),('frames',[ctypes.c_ushort]),('start',[]),
                     ('stop',[]),('running',[]),('off',[]),('readback',[ctypes.POINTER(ctypes.c_uint32)])]:
        f=getattr(lib,'k3_radar_'+key);f.argtypes=args;f.restype=ctypes.c_int
    return lib


def require_zero(op, result):
    if result:raise RuntimeError(f'{op}: {result}')


def run(session):
    session=Path(session).resolve()
    cfg=json.loads((session/'live_config.json').read_text())
    meta=json.loads((session/'imaging_input.json').read_text())
    release=Path(cfg['release']);frames=cfg['frames'];size=meta['segment_bytes']
    replay=cfg['source']=='archive-over-loopback-udp'
    local,peer,port=('127.0.0.1','127.0.0.1',24098) if replay else ('192.168.33.30','192.168.33.180',4098)
    hw=proc=None;stream=init=started=False
    radar=session/'radar';receipt={'source':cfg['source'],'requested_frames':frames}
    def mark(k,v=True):receipt[k]=v;write_json(session/'capture.json',receipt)
    try:
        if not replay:
            pr=probe_dca(peer,4096,1.,bind_ip=local)
            mark('dca_probe',pr)
            if not all(r['ok'] for r in pr['results']):
                raise RuntimeError('DCA1000 did not acknowledge control over end1')
            for target in ('radar','fpga'):
                reply=reset_dca_target(peer,4096,target,bind_ip=local)
                if not reply['ok']:raise RuntimeError('DCA reset failed: '+target)
            time.sleep(1.)
            hw=radar_library(release/'lib/libk3radar.so')
            init=True  # TI may have started its IRQ thread before returning a boot error.
            require_zero('AWR2243_init',hw.k3_radar_init(os.fsencode(session/'radar_config_snapshot.cfg')))
            mark('awr_initialized')
            # Full-size UDP payloads only: one extra physical frame supplies the final tail.
            require_zero('AWR2243_setFrameCfg',hw.k3_radar_frames(frames+1))
            words=(ctypes.c_uint32*len(KEYS))()
            require_zero('AWR2243 readback',hw.k3_radar_readback(words))
            actual=dict(zip(KEYS,words));mark('sensor_readback',actual)
            if actual!=cfg['expected_registers']:
                raise RuntimeError(f'AWR2243 config differs: {[(k,actual[k],v) for k,v in cfg["expected_registers"].items() if actual[k]!=v]}')
            mark('programmed_sensor_frames',frames+1)
            configure_dca_capture(peer,4096,session/'dca_config_snapshot.json',bind_ip=local)
        with (session/'receiver.log').open('w') as log:
            # Allow about one second of ADC to absorb a temporary writer stall.
            # Bound resident memory independently of capture duration.
            packets=min(65536,max(8192,math.ceil(size*meta['timing']['frame_rate_hz']/1456)))
            mark('receiver_queue_packets',packets)
            proc=subprocess.Popen([str(release/'bin/dca_segment_receiver'),'--bind-ip',local,
                '--source-ip',peer,'--port',str(port),'--discover-source-port','1','--session',str(session),
                '--chirp-bytes',str(meta['bytes_per_chirp']),'--segment-bytes',str(size),'--max-bytes',str(size*frames),
                '--queue-packets',str(packets),'--reorder-window','64','--evidence-packets','8',
                '--idle-timeout-ms','5000','--reserve-bytes',str(1024**3)],stdout=log,stderr=subprocess.STDOUT)
        ready=radar/'receiver_live.json';deadline=time.monotonic()+7
        while not ready.exists():
            if proc.poll() is not None or time.monotonic()>deadline:raise RuntimeError('receiver failed to bind; see receiver.log')
            time.sleep(.01)
        if replay:
            r=Path(cfg['replay_session']);m=json.loads((r/'imaging_input.json').read_text())
            files=sorted((r/m['raw_directory']).glob('segment_*.bin'),key=lambda f:int(f.stem.split('_')[-1]))[:2]
            send_archive(files,frames,size,meta['timing']['frame_rate_hz'],port)
        else:
            start_dca_stream(peer,4096,bind_ip=local);stream=True
            require_zero('AWR2243_sensorStart',hw.k3_radar_start());started=True;mark('sensor_started')
        rc=proc.wait(timeout=12+math.ceil(frames/meta['timing']['frame_rate_hz']))
        quality=json.loads((radar/'radar_quality_summary.json').read_text())
        mark('complete_frames',quality['complete_segments'])
        if rc or quality['complete_segments']!=frames:raise RuntimeError(quality.get('error') or 'capture incomplete')
    except BaseException as e:
        mark('error',str(e) or type(e).__name__);raise
    finally:
        errs=[]
        if started:
            # The receiver finishes on frame N; the sensor is programmed for N+1.
            # Let the last hardware frame send its normal end event before sending
            # a competing SPI stop. Abort/error paths still request a stop immediately.
            if receipt.get('complete_frames')==frames and 'error' not in receipt:
                deadline=time.monotonic()+max(.25,2/meta['timing']['frame_rate_hz'])
                while hw.k3_radar_running() and time.monotonic()<deadline:time.sleep(.005)
            if hw.k3_radar_running():
                rc=hw.k3_radar_stop()
                mark('sensor_stop',{'method':'stop_command','return_code':rc})
                if rc and hw.k3_radar_running():errs.append(f'stop sensor: {rc}')
            else:mark('sensor_stop',{'method':'frame_end_event'})
        if stream:
            try:stop_dca_stream(peer,4096,bind_ip=local)
            except Exception as e:errs.append(str(e))
        if init:
            rc=hw.k3_radar_off()
            if rc:errs.append(f'power off: {rc}')
        if proc and proc.poll() is None:
            proc.terminate()
            try:proc.wait(2)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        mark('cleanup_errors',errs)
        if errs and 'error' not in receipt:raise RuntimeError('; '.join(errs))


if __name__=='__main__':
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    run(sys.argv[1])
