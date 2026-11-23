"""Matched K3 full-frame FFT timings with a literal double-shift NumPy reference."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
from nx_cpu import NxFront
from nx_profile import resolve_profile


def reference(words, lane=0):
    x = words[:, :, lane].astype(np.complex128)
    x.imag = words[:, :, lane+4]
    x[:, :100] = 0
    shift = np.fft.fftshift
    r = shift(np.fft.fft(shift(x, axes=1), axis=1), axes=1)
    r = np.roll(r, x.shape[1]//2, axis=1)
    r[:, :20] = r[:, -20:] = 0
    return shift(np.fft.fft(shift(r, axes=0), axis=0), axes=0)


def compare(value, ref):
    rel = float(np.max(np.abs(value-ref))/max(1., np.max(np.abs(ref))))
    if not np.isfinite(rel) or rel > 1e-11:
        raise AssertionError(f'full complex spectrum differs: {rel}')
    return rel


def measure(words, a, lane):
    na, nr = words[0].shape[:2]
    refs = [reference(w, lane) for w in words]
    with ExitStack() as stack:
        calls = {}
        if a.baseline_library and na%2==0:
            old = NxFront(a.baseline_library, na, nr, a.baseline_threads or a.threads, lane, 16)
            stack.callback(old.close)
            calls['previous_rows16'] = old.full
        for tile in a.tiles:
            plan = NxFront(a.library, na, nr, a.threads, lane, tile)
            stack.callback(plan.close)
            if 'rows' in a.layouts: calls[f'rows{tile}'] = plan.full
            if 'packed' in a.layouts:
                plan.enable_packed()
                calls[f'packed{tile}'] = plan.complete
        errors = {k: max(compare(fn(w), r) for w, r in zip(words, refs)) for k, fn in calls.items()}
        names = list(calls)
        samples = {k: [] for k in names}
        for i in range(a.warmup+a.reps):
            w = words[i % len(words)]
            order = names[i % len(names):] + names[:i % len(names)]
            if (i//len(names)) % 2: order.reverse()
            for k in order:
                t = time.perf_counter_ns()
                calls[k](w)
                dt = (time.perf_counter_ns()-t)/1e6
                if i >= a.warmup: samples[k].append(dt)
        return {'shape':[na, nr], 'lane':lane, 'error_over_peak':errors, 'ms':{
            k:dict(zip(('p50','p95'), np.percentile(v, [50,95]).tolist())) for k,v in samples.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--baseline-library', type=Path, help='optional previous build, run on even chirp counts only')
    p.add_argument('--baseline-threads', type=int, help='defaults to --threads')
    p.add_argument('--session', type=Path, help='add actual completed frames from this session')
    p.add_argument('--frame-count', type=int, choices=(1,2), default=2)
    p.add_argument('--synthetic', nargs='*', default=['63x512','64x512','96x768','127x258','128x1024','192x1024','256x1024'])
    p.add_argument('--tiles', nargs='+', type=int, default=[16])
    p.add_argument('--layouts', nargs='+', choices=('rows','packed'), default=['rows','packed'])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--warmup', type=int, default=40)
    p.add_argument('--reps', type=int, default=240)
    a = p.parse_args()
    if a.warmup < 1 or a.reps < 1: p.error('positive warmup and reps required')
    result = {'scope':'hot int16 words to complete complex128 spectrum, one frame in flight, no file I/O or remap',
              'warmup':a.warmup, 'reps':a.reps, 'threads':a.threads,
              'baseline_threads':(a.baseline_threads or a.threads) if a.baseline_library else None,'cases':[]}
    if a.session:
        m = json.loads((a.session/'imaging_input.json').read_text())
        profile = resolve_profile(m, snapshot=a.session/'radar_config_snapshot.cfg')
        na,nr = profile.chirps,profile.samples
        paths = sorted((a.session/m['raw_directory']).glob('segment_*.bin'))[:a.frame_count]
        if not paths or any(f.is_symlink() or f.stat().st_size != 16*na*nr for f in paths):
            raise ValueError('expected complete physical frame files')
        frames = [np.fromfile(f,'<i2').reshape(na,nr,8) for f in paths]
        result['cases'].append({'source':'recorded','files':[f.name for f in paths],**measure(frames,a,0)})
    rng = np.random.default_rng(32771)
    for shape in a.synthetic:
        na, nr = map(int, shape.split('x'))
        frames = [rng.integers(-32768,32768,(na,nr,8),dtype='<i2') for _ in range(2)]
        result['cases'].append({'source':'synthetic',**measure(frames,a,2)})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
