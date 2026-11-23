"""Time the two real FFTW calls in one ADC frontend; read-only, no detector or driver."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np


def describe_plans(lib):
    """Rebuild matching single-worker FFTW_ESTIMATE plans using the already loaded library."""
    ptr, integer = ct.c_void_p, ct.c_int
    try:version = ct.string_at(ct.addressof(ct.c_char.in_dll(lib, 'fftw_version'))).decode()
    except ValueError:version = None
    if not hasattr(lib, 'fftw_sprint_plan'):
        return {'version':version, 'detail':'loaded library does not export fftw_sprint_plan'}
    def bind(name, args, ret):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ret
        return fn
    alloc = bind('fftw_malloc', [ct.c_size_t], ptr)
    release = bind('fftw_free', [ptr], None)
    plan1 = bind('fftw_plan_dft_1d', [integer, ptr, ptr, integer, ct.c_uint], ptr)
    many = bind('fftw_plan_many_dft', [integer, ct.POINTER(integer), integer, ptr, ptr, integer,
                integer, ptr, ptr, integer, integer, integer, ct.c_uint], ptr)
    serialize = bind('fftw_sprint_plan', [ptr], ptr)
    destroy = bind('fftw_destroy_plan', [ptr], None)
    set_threads = bind('fftw_plan_with_nthreads', [integer], None)
    old_threads = bind('fftw_planner_nthreads', [], integer)()
    free = ct.CDLL(None).free
    free.argtypes, free.restype = [ptr], None
    tmp = [alloc(128 * 16 * 16) for _ in range(2)]
    try:
        if not all(tmp):raise MemoryError()
        set_threads(1)
        plans = {'version': version}
        for name, make in [('range', lambda: plan1(1024, *tmp, -1, 64)),
                ('slow', lambda: many(1, ct.byref(integer(128)), 16, tmp[0], None, 16, 1,
                                      tmp[1], None, 16, 1, -1, 64))]:
            h = make()
            if not h:raise RuntimeError('cannot recreate plan')
            try:
                data = serialize(h)
                if not data:raise RuntimeError('cannot serialize plan')
                try:plans[name] = ct.string_at(data).decode()
                finally:free(data)
            finally:destroy(h)
        return plans
    finally:
        set_threads(old_threads)
        for addr in tmp:
            if addr:release(addr)


def run(a):
    sys.path.insert(0, str(a.lab.resolve()))
    from nx_cpu import NxFront
    data = a.frame.read_bytes()
    if len(data) != 128 * 1024 * 16:raise ValueError('expected one headerless complete frame')
    words = np.frombuffer(data, '<i2').reshape(128, 1024, 8).copy()
    if a.repetitions < 1 or a.warmup < 1:raise ValueError('positive iteration counts required')
    f = NxFront(a.library, 128, 1024, 4, lane=0, az_tile=16)
    try:
        baseline = f.full(words).copy()
        raw, ring, spec = words.ctypes.data, f.ring.ctypes.data, f.spectrum.ctypes.data
        def pair():
            t0 = time.perf_counter_ns();f._range(f.handle, raw, 128, 0, ring)
            t1 = time.perf_counter_ns();f._az(f.handle, ring, 0, spec)
            t2 = time.perf_counter_ns()
            return [(t1-t0)/1e6, (t2-t1)/1e6, (t2-t0)/1e6]
        for _ in range(a.warmup):pair()
        samples = np.array([pair() for _ in range(a.repetitions)])
        if not np.array_equal(baseline, f.spectrum):raise RuntimeError('differs from NxFront.full')
        metrics = {name:dict(zip(('p50','p95'),np.percentile(samples[:,i],[50,95]).tolist()))
                   for i,name in enumerate(('unpack_range_fft_mask', 'strip_copy_slow_fft_store','pair_wall'))}
        return {'label':a.label,'frame_sha256':hashlib.sha256(data).hexdigest(),'ms':metrics,
                'warmup':a.warmup,'measurements':len(samples),'threads':4,'slow_strip':16,
                'precision':'complex128','matches_unsplit':True,'matched_plan_examples':describe_plans(f.lib)}
    finally:f.close()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('frame',type=Path);p.add_argument('--library',type=Path,required=True)
    p.add_argument('--lab',type=Path,required=True);p.add_argument('--label',required=True)
    p.add_argument('--warmup',type=int,default=40);p.add_argument('--repetitions',type=int,default=240)
    print(json.dumps(run(p.parse_args())))
