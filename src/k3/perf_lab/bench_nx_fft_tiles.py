"""Time the same range/azimuth FFT using adjacent-column strips. Verify a wrapped chirp ring and full output."""
import argparse,json,time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from nx_cpu import NxFront
from bench_nx_source import difference
def main():
    p=argparse.ArgumentParser()
    for k in ('data','lib','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--rounds',type=int,default=60);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    m=json.loads((a.data/'imaging_input.json').read_text());na,nr=m['chirps_per_frame'],m['adc_samples']
    fs=sorted((a.data/m['raw_directory']).glob('segment_*.bin'));ws=[np.fromfile(f,'<i2').reshape(na,nr,8) for f in fs]
    if len(ws)!=2:raise ValueError('two measured files required')
    rng=np.random.default_rng(830);samples=ws+[rng.integers(-32768,32767,ws[0].shape,'i2')];tiles=[0,4,8,16,32,64];cost={};errors={};times={k:[] for k in tiles};only={k:[] for k in tiles}
    with ExitStack() as st:
        plans={}
        for k in tiles:
            t=time.perf_counter();plans[k]=NxFront(a.lib,na,nr,a.threads,az_tile=k);st.callback(plans[k].close);cost[k]=1000*(time.perf_counter()-t)
        for k in tiles:
            trial=plans[k];rows=[]
            for w in samples:
                baseline=plans[0].full(w).copy();out=trial.full(w)
                d=difference(out,baseline)
                if max(d.values())>2e-12:raise RuntimeError((k,d))
                rows.append({'full_array_bit_equal':bool(np.array_equal(baseline.view('u8'),out.view('u8'))),**d})
            # Controlled continuous synthetic stream only. The historical files do not provide these uniform boundaries.
            seq=rng.integers(-32768,32767,(na+23,nr,8),'i2');dt=1/3898.
            trial.reset()
            if trial.push(seq[:67],0,np.arange(67)*dt,dt,'test') is not None:raise RuntimeError('partial aperture')
            v=trial.push(seq[67:],67,np.arange(67,len(seq))*dt,dt,'test').copy()
            ref=plans[0].full(seq[-na:]);d=difference(v,ref)
            if max(d.values())>2e-12:raise RuntimeError(('wrapped ring',k,d))
            rows.append({'case':'wrapped synthetic stream','full_array_bit_equal':bool(np.array_equal(v.view('u8'),ref.view('u8'))),**d});errors[k]=rows
        for j in range(a.rounds):
            order=tiles[j%6:]+tiles[:j%6]
            if j//6%2:order=order[::-1]
            for k in order:
                f=plans[k];t=time.perf_counter();f.full(ws[j%2]);u=time.perf_counter()
                f._az(f.handle,f.ring.ctypes.data,0,f.spectrum.ctypes.data);v=time.perf_counter()
                times[k].append((u-t)*1000);only[k].append((v-u)*1000)
    report={'source':'two changing historical physical frames; in-memory 4I+4Q words to complex spectrum; extra azimuth measurement reuses the just-computed range profiles','fft_shape':[na,nr],
            'threads':a.threads,'plan_ms':cost,'full_ms':times,'az_only_ms':only,'errors':errors}
    a.output.write_text(json.dumps(report,indent=2));print({k:round(float(np.median(v)),3) for k,v in times.items()},flush=True)
if __name__=='__main__':main()
