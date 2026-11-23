"""One exact source snapshot and one persistent output tensor per slot. Returned tensor is borrowed and read-only."""
import ctypes as ct,weakref
import numpy as np
from nx_cpu import _abi,P,I

class TemporalInput:
    def __init__(self,plan,kind='gray8',tile=(32,16)):
        kinds={'gray8':0,'rgb':1,'index16':2}
        if kind not in kinds:raise ValueError('unsupported source kind')
        self.plan=plan;self.kind=kind;self.dtype=np.dtype('u2' if kind=='index16' else 'u1')
        self.shape=(plan.h,plan.w,3) if kind=='rgb' else (plan.h,plan.w)
        self.xx=plan.new_buffer();self.view=self.xx.view();self.view.flags.writeable=False;self.stats=np.zeros(5,'i8')
        l=plan.lib;self.h=_abi(l,'pi_delta_create',[P,I,I,I],P)(plan.handle,kinds[kind],*tile)
        if not self.h:raise ValueError('invalid temporal tile geometry or source type')
        self._release=weakref.finalize(self,_abi(l,'pi_delta_free',[P],None),self.h)
        self._apply=_abi(l,'pi_delta_apply',[P,P,P,P],I);self._reset=_abi(l,'pi_delta_reset',[P],None)
    def reset(self):
        if not self._release.alive:raise RuntimeError('closed')
        self._reset(self.h)
    def prepare(self,source):
        if not self._release.alive or not self.plan._release.alive:raise RuntimeError('closed')
        x=np.asarray(source)
        if x.shape!=self.shape or x.dtype!=self.dtype:raise ValueError('source type or geometry changed; construct a new plan')
        if self.kind!='rgb' and self.plan.levels!=(1<<(8*x.itemsize)) and int(x.max())>=self.plan.levels:raise ValueError('index outside palette')
        x=np.ascontiguousarray(x)
        if self._apply(self.h,x.ctypes.data,self.xx.ctypes.data,self.stats.ctypes.data):raise RuntimeError('temporal interpolation failed')
        return self.view
    def close(self):self._release()
