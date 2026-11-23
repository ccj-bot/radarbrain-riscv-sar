"""Compare an identical completed frame and complex128 output contract, single frame in flight."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

M,N=128,1024

def bench(call,warmup,reps):
    for _ in range(warmup):call()
    a=[]
    for _ in range(reps):
        start=time.perf_counter_ns();call();a.append((time.perf_counter_ns()-start)/1e6)
    return {'p50_ms':float(np.percentile(a,50)),'p95_ms':float(np.percentile(a,95)),
            'n':reps,'warmup':warmup,'samples_ms':a}

def run():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['fftw','cuda'])
    p.add_argument('frame',type=Path);p.add_argument('--library',type=Path);p.add_argument('--lab',type=Path)
    p.add_argument('--label',required=True);p.add_argument('--reps',type=int,default=240);p.add_argument('--warmup',type=int,default=40)
    a=p.parse_args();blob=a.frame.read_bytes()
    if len(blob)!=M*N*16:raise ValueError('requires one completed frame')
    w=np.frombuffer(blob,'<i2').reshape(M,N,8).copy()
    x=w[:,:,0].astype(np.float64)+1j*w[:,:,4];x[:,:100]=0
    r=np.fft.fft(x,axis=1);r[:,1::2]*=-1;r[:,:20]=0;r[:,-20:]=0
    d=np.fft.fft(r,axis=0);d[1::2]*=-1;s=np.fft.fftshift(d,axes=0)
    def compare(z,ref):
        peak=np.abs(ref).max();rel=np.abs(z-ref).max()/max(1,peak)
        if not np.isfinite(rel) or rel>1e-11:raise ValueError(f'complex result mismatch: {rel}')
        return float(rel)
    rec={'label':a.label,'mode':a.mode,'frame_sha256':hashlib.sha256(blob).hexdigest(),
         'dimensions':[M,N],'precision':'complex128','input_host_B':w.nbytes,'output_host_B':s.nbytes,
         'scope':'one frame at a time; hot memory, reusable buffers/plans; no file I/O, imaging remap, detector or display',
         'numpy':np.__version__}
    if a.mode=='fftw':
        if not a.library or not a.lab:raise ValueError('fftw needs --library and --lab')
        sys.path.insert(0,str(a.lab.resolve()));from nx_cpu import NxFront
        f=NxFront(a.library,M,N,threads=4,lane=0,az_tile=16)
        try:
            f.full(w);rec['range_error_over_peak']=compare(f.ring,r);rec['final_error_over_peak']=compare(f.spectrum,s)
            rec['host_to_host']=bench(lambda:f.full(w),a.warmup,a.reps)
            rec['fftw_threads_outer']=4;rec['slow_fft_strip']=16;rec['library_sha256']=hashlib.sha256(a.library.read_bytes()).hexdigest()
            if hasattr(os,'sched_getaffinity'):rec['allowed_cpus']=sorted(os.sched_getaffinity(0))
        finally:f.close()
    else:
        import torch
        with torch.inference_mode():
            dev='cuda:0';rec['torch']=torch.__version__;rec['cuda']=torch.version.cuda;rec['gpu']=torch.cuda.get_device_name(dev)
            host_words=torch.from_numpy(w).pin_memory(); raw=torch.empty_like(host_words,device=dev)
            host_spec=torch.empty((M,N),dtype=torch.complex128,pin_memory=True)
            gx,gr,gd,gs=[torch.empty((M,N),dtype=torch.complex128,device=dev) for _ in range(4)]
            def compute():
                gx.real.copy_(raw[:,:,0]);gx.imag.copy_(raw[:,:,4]);gx[:,:100].zero_()
                torch.fft.fft(gx,dim=1,out=gr);gr[:,1::2].neg_();gr[:,:20].zero_();gr[:,-20:].zero_()
                torch.fft.fft(gr,dim=0,out=gd);gd[1::2].neg_()
                gs[:64].copy_(gd[64:]);gs[64:].copy_(gd[:64])
            def transfer():
                raw.copy_(host_words,non_blocking=True);compute();host_spec.copy_(gs,non_blocking=True);torch.cuda.synchronize(dev)
            def resident():
                compute();torch.cuda.synchronize(dev)
            transfer();rec['range_error_over_peak']=compare(gr.cpu().numpy(),r);rec['final_error_over_peak']=compare(host_spec.numpy(),s)
            rec['host_to_host']=bench(transfer,a.warmup,a.reps)
            rec['device_resident']=bench(resident,a.warmup,a.reps)
            rec['copies']='pinned input H2D (2 MiB) and pinned output D2H (2 MiB); resident case excludes both'
    print(json.dumps(rec,ensure_ascii=True))
if __name__=='__main__':run()
