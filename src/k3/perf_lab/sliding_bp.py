"""Incremental BP over immutable contiguous chirp blocks on a fixed world grid.

The caller supplies physical aperture positions and an epoch for the coherent phase
reference. A window is emitted only when all of its block IDs and timestamps are
contiguous. This class is single-caller; never pass a new grid with retained blocks.
"""
import ctypes
from collections import deque
import numpy as np

class SlidingBP:
    def __init__(self,geometry,compressor,block_chirps,window_blocks,chirp_period_s,rebase_every=32,descriptor=None,first_block_id=0):
        if block_chirps<1 or window_blocks<2 or not np.isfinite(chirp_period_s) or chirp_period_s<=0 or rebase_every<1:raise ValueError('invalid sliding aperture')
        # geometry.ap specifies the full permissible *world-coordinate* trajectory envelope,
        # not a promise to concatenate arbitrary physical acquisition frames.
        self.g=geometry;self.comp=compressor;self.block=block_chirps;self.window=window_blocks
        self.descriptor=descriptor;self.first_block_id=first_block_id;self.fast_blocks=0;self.direct_blocks=0
        if descriptor is not None and (descriptor.strip is not geometry.strip or descriptor.shape!=geometry.shape or descriptor.nm!=len(geometry.ap)):
            raise ValueError('descriptor must belong to this grid and trajectory')
        self.planned_ap=geometry.ap.copy()
        if (compressor.first,compressor.count,compressor.nr,compressor.nfft)!=(geometry.strip.first,geometry.strip.count,geometry.strip.nr,geometry.strip.nfft):raise ValueError('incompatible strip plan')
        self.period=chirp_period_s;self.rebase_every=rebase_every;self.amin=float(min(geometry.ap));self.amax=float(max(geometry.ap));self.resets=0
        self.x=geometry.x.copy();self.y=geometry.y.copy();self.x.flags.writeable=False;self.y.flags.writeable=False
        self.dr=geometry.dr;self.fc=geometry.fc;self.threads=geometry.threads;self.shape=geometry.shape
        self.reset()
    def reset(self):
        self.ring=deque();self.total=np.zeros(self.shape,np.complex128);self.next_id=None;self.next_time=None;self.epoch=None;self.since_rebase=0
    def _reset_on_gap(self):self.resets+=1;self.reset()
    def push(self,block_id,times_s,aperture_x,echo,phase_epoch):
        if not isinstance(block_id,(int,np.integer)) or phase_epoch is None:raise ValueError('block ID and phase epoch required')
        ap=np.ascontiguousarray(aperture_x,dtype=np.float64);ts=np.asarray(times_s,dtype=np.float64)
        if ap.shape!=(self.block,) or ts.shape!=ap.shape or echo.shape!=(self.block,self.comp.nr) or not np.isfinite(ap).all() or not np.isfinite(ts).all() or not np.isfinite(echo).all():self._reset_on_gap();raise ValueError('malformed block')
        if ap.min()<self.amin or ap.max()>self.amax:self._reset_on_gap();raise ValueError('positions outside fixed range-strip envelope')
        tol=max(self.period*1.e-5,4.*np.spacing(max(1.,float(np.abs(ts).max()))))
        if np.max(np.abs(np.diff(ts)-self.period),initial=0)>tol:
            self._reset_on_gap();raise ValueError('physical timing discontinuity inside block')
        if self.next_id is not None and (block_id!=self.next_id or phase_epoch!=self.epoch or abs(ts[0]-self.next_time)>tol):self._reset_on_gap()
        hr,hi=self.comp.compress(echo);start=(block_id-self.first_block_id)*self.block
        if self.descriptor is not None and 0<=start<=len(self.planned_ap)-self.block and np.array_equal(self.planned_ap[start:start+self.block],ap):
            z=self.descriptor.focus_block(start,hr,hi);self.fast_blocks+=1
        else:
            re=np.empty(self.shape,np.float64);im=np.empty_like(re)
            self.g.lib.bp_strip(self.x,self.y,self.x.size,ap,self.block,hr,hi,hr.shape[1],self.dr,self.fc,re,im,self.threads,self.comp.first)
            z=re+1j*im;self.direct_blocks+=1
        if len(self.ring)==self.window:self.total-=self.ring.popleft()
        self.ring.append(z);self.total+=z;self.since_rebase+=1
        if self.since_rebase>=self.rebase_every:
            self.total.fill(0)
            for a in self.ring:self.total+=a
            self.since_rebase=0
        self.next_id=block_id+1;self.next_time=ts[-1]+self.period;self.epoch=phase_epoch
        return self.total/self.window if len(self.ring)==self.window else None
