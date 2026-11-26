"""Standalone K3 ADC-file imager. Produces full Gray8 or original-palette RGB; no ONNX model or detection session."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from intensity_gray import GrayRenderer
from nx_energy import EnergyFrame
from palette_input import DisplayPalette, rgb_table
from replay_k3 import NxSingleFrame


class StandaloneImager:
    """Gray/RGB buffers belong to the imager. A synchronous consumer must copy a frame if it keeps it."""
    def __init__(self, stack, source, libs, velocity, spacing=.03, threads=4, slots=2, geometry='auto', fft_threads=None, fft_layout='rows', *, live=False):
        if slots not in (1, 2):
            raise ValueError('expected one or two imaging slots')
        self.nx = NxSingleFrame(stack, source, libs, velocity, spacing, threads, 'spline-cell', 16, geometry, fft_threads, fft_layout,live=live)
        self.read = self.nx.reader(True)
        r = self.nx.remap
        self.frames = [stack.enter_context(EnergyFrame(r, narrow=True)) for _ in range(slots)]
        self.gray = stack.enter_context(GrayRenderer(libs / 'libintensity.so', (1, r.active),
                                                   threads, flip_y=False, certify=True))
        self.active = np.empty((1, r.active), 'u1')
        self.raster, self.write_gray = r.fixed_gray_raster()
        self.rgb = None
        self.palette = DisplayPalette(libs / 'libpalette.so', rgb_table('nx-jet15000-white0'), threads)
        self.worker = stack.enter_context(ThreadPoolExecutor(1)) if slots == 2 else None

    def _image(self, slot, path):
        self.frames[slot].update(self.nx.front.complete(self.read(path)))

    def _finish(self, slot, color):
        self.frames[slot].gray(self.gray, self.active)
        self.write_gray(self.active)
        if not color:
            return self.raster
        if self.rgb is None:
            self.rgb = np.empty((*self.raster.shape, 3), 'u1')
        return self.palette.rgb(self.raster, self.rgb)

    def run(self, paths, color=False, consume=None):
        tasks = iter(paths)
        if self.worker is None:
            for f in tasks:
                self._image(0, f)
                frame = self._finish(0, color)
                if consume is not None:
                    consume(f, frame)
            return
        pending = deque()
        def submit(slot):
            f = next(tasks, None)
            if f is not None:
                pending.append((slot, f, self.worker.submit(self._image, slot, f)))
        for slot in range(len(self.frames)):
            submit(slot)
        while pending:
            slot, f, ready = pending.popleft()
            ready.result()
            frame = self._finish(slot, color)
            if consume is not None:
                consume(f, frame)
            submit(slot)

    def run_live(self, paths, consume, color=False):
        """A file generator may block for the next radar frame; deliver the preceding image independently."""
        if self.worker is None:
            return self.run(paths,color,consume)
        def deliver(path,slot,image_done):
            image_done.result()
            consume(path,self._finish(slot,color))
        pending=[None]*len(self.frames)
        with ThreadPoolExecutor(1) as finish:
            for i,path in enumerate(paths):
                slot=i%len(pending)
                if pending[slot] is not None:pending[slot].result()
                ready=self.worker.submit(self._image,slot,path)
                pending[slot]=finish.submit(deliver,path,slot,ready)
            for task in pending:
                if task is not None:task.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data','libs','output'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--velocity-mps',type=float,required=True)
    p.add_argument('--spacing',type=float,default=.03)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--slots',type=int,choices=[1,2],default=2)
    p.add_argument('--format',choices=['gray','rgb'],default='gray')
    p.add_argument('--geometry',choices=['auto','contract','nx-legacy'],default='auto')
    p.add_argument('--fft-threads',type=int,choices=range(1,9),help='FFT workers only; remapping still uses --threads')
    p.add_argument('--fft-layout',choices=['rows','packed','auto'],default='rows')
    p.add_argument('--benchmark-frames',type=int,default=0,help='reopen and image each scheduled file; measure the entire loop without PNG encoding')
    p.add_argument('--no-png',action='store_true')
    a=p.parse_args()
    if a.output.exists() or a.benchmark_frames<0 or not np.isfinite(a.velocity_mps) or a.velocity_mps<=0:
        raise ValueError('fresh output, positive velocity and nonnegative benchmark length required')
    color=a.format=='rgb'
    with ExitStack() as stack:
        imager=StandaloneImager(stack,a.data,a.libs,a.velocity_mps,a.spacing,a.threads,a.slots,a.geometry,a.fft_threads,a.fft_layout)
        files=imager.nx.files
        if not files:raise ValueError('no completed ADC frame files')
        a.output.mkdir(parents=True)
        rows=[]
        def emit(f,image):
            rows.append({'input':f.name,'gray_sha256':hashlib.sha256(imager.raster).hexdigest(),
                         'output_sha256':hashlib.sha256(image).hexdigest()})
            if not a.no_png:
                Image.fromarray(image).save(a.output/(f.stem+'.png'),compress_level=1)
        imager.run(files,color,emit)
        bench=None
        if a.benchmark_frames:
            def paths(n):return (files[i%len(files)] for i in range(n))
            imager.run(paths(8),color)
            t=time.perf_counter()
            imager.run(paths(a.benchmark_frames),color)
            seconds=time.perf_counter()-t
            idx=(a.benchmark_frames-1)%len(files)
            result=imager.rgb if color else imager.raster
            if hashlib.sha256(result).hexdigest()!=rows[idx]['output_sha256']:raise RuntimeError('last frame hash changed during benchmark')
            bench={'frames':a.benchmark_frames,'seconds':seconds,'fps':a.benchmark_frames/seconds}
        import sys
        report={'source_shape_hw':imager.raster.shape,'frame_profile':imager.nx.profile.report(),'spacing_m':a.spacing,'velocity_mps':a.velocity_mps,
                'format':a.format,'slots':a.slots,'math_threads':a.threads,'fft_threads':imager.nx.fft_threads,
                'fft_plan':imager.nx.fft_selection,'onnxruntime_loaded':'onnxruntime' in sys.modules,
                'inputs':rows,'benchmark':bench,'scope':'page-cached ADC file reopen/read, FFT, natural spline, current intensity and full raster, including coloring for RGB. Warm throughput includes fill/drain, excludes PNG, hashing, model, sensor and acquisition.'}
        (a.output/'imaging.json').write_text(json.dumps(report,indent=2))
        print(a.format,a.slots,bench,'onnxruntime_loaded:',report['onnxruntime_loaded'],flush=True)

if __name__=='__main__':
    main()
