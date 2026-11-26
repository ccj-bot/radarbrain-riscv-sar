"""Optional offline audit of physical-frame length, hardware readback and first-frame FFT."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'perf_lab'))
from bench_chirp_fft import reference,compare
from nx_cpu import NxFront


def check(s):
    read=lambda f:json.loads((s/f).read_text())
    m,c,cap,result=map(read,('imaging_input.json','live_config.json','capture.json','live_result.json'))
    records=list(csv.DictReader((s/'radar/radar_segments.csv').open()))
    na,nr=m['chirps_per_frame'],m['adc_samples'];size=16*na*nr
    if not len(records)==cap['complete_frames']==result['completed_frames']==c['frames']:
        raise ValueError(f'incomplete session: {s}')
    for i,row in enumerate(records):
        path=s/m['raw_directory']/f'segment_{i}.bin'
        if int(row['segment_index'])!=i or row['quality_status']!='ok' or path.stat().st_size!=size:
            raise ValueError(f'incomplete frame {i} in {s}')
    regs=cap.get('sensor_readback')
    if c['source']=='DCA1000-physical' and regs!=c.get('expected_registers'):
        raise ValueError('different requested and measured configuration')
    first=np.fromfile(s/m['raw_directory']/'segment_0.bin',dtype='<i2').reshape(na,nr,8)
    f=NxFront(Path(c['release'])/'lib/libnx_front.so',na,nr,4,0,16)
    try:err=compare(f.full(first),reference(first))
    finally:f.close()
    with Image.open(s/'frame-000000.png') as im:
        raster=list(im.size);levels=len(im.getcolors(256) or [])
    q=result['quality'];t=m['timing']
    sampled=result.get('detection')
    if sampled:
        imgs=[json.loads(line) for line in (s/'frames.jsonl').read_text().splitlines()]
        ids=[json.loads(line)['index'] for line in (s/'detections.jsonl').read_text().splitlines()]
        submitted=[r['index'] for r in imgs if r['detection']=='submitted']
        if ([r['index'] for r in imgs]!=list(range(len(records))) or submitted!=ids or
                len(ids)!=sampled['completed'] or any(i%sampled['every'] for i in ids) or
                len(range(0,len(imgs),sampled['every']))!=len(ids)+sampled['skipped_busy']):
            raise ValueError('sampled detector results do not match the selected physical frames')
    return dict(session=s.name,source=c['source'],mode=result['mode'],chirps=na,samples=nr,
        result_kind=result.get('result_kind','gray' if result['mode']=='gray' else 'detection'),
        result_fps=result.get('result_fps'),sampled_detection=sampled,
        pri_us=t['chirp_period_us'],fs_msps=t['adc_sample_rate_hz']/1e6,
        slope_mhz_us=t['frequency_slope_mhz_per_us'],configured_fps=t['frame_rate_hz'],
        received_fps=result['input_fps'],completed=len(records),frame_bytes=size,
        hardware_readback_matches=regs==c['expected_registers'] if regs is not None else None,
        packet_gaps=q['byte_gaps'],sequence_mismatches=q['sequence_mismatches'],queue_overflows=q['queue_overflows'],
        zero_doppler_row=result['profile']['zero_doppler_row'],range_step_m=result['profile']['range_step_m'],
        doppler_step_hz=result['profile']['doppler_step_hz'],image_wh=raster,first_frame_levels=levels,
        first_spectrum_error_over_peak=err,latency_ms=result['last_packet_to_result_ms_p50_p95'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sessions',type=Path,nargs='+')
    print(json.dumps([check(s) for s in p.parse_args().sessions],indent=2))
