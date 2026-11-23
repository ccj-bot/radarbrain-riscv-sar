"""Use bounded, reusable CPU OrtValue buffers and the installed SpacemiT C API. Synchronous, single consumer."""
import ctypes as ct
from collections import OrderedDict
from pathlib import Path
import numpy as np
from nx_cpu import _abi,P,I
class NativeOrt:
    def __init__(self,library,model,bind=False,profile=None,arena=True,capacity=4):
        if capacity<1:raise ValueError('positive input buffer capacity required')
        self.lib=l=ct.CDLL(str(Path(library).resolve()));self.buffers=OrderedDict();self.bind=bind;self.capacity=capacity
        self.error=ct.create_string_buffer(1024);n=ct.c_size_t;self._newbuf=_abi(l,'k3ort_buffers',[P,P,P,I,P,n],P);self._dropbuf=_abi(l,'k3ort_drop_buffers',[P],None)
        self._run=_abi(l,'k3ort_eval',[P,I,P,n],I);self._free=_abi(l,'k3ort_free',[P],None);self._profile=_abi(l,'k3ort_end_profile',[P,P,n],I)
        shapes=np.empty(7,'i4');fn=_abi(l,'k3ort_new',[ct.c_char_p,I,ct.c_char_p,I,P,P,n],P)
        self.h=fn(bytes(Path(model)),8,bytes(Path(profile)) if profile else b'',int(arena),shapes.ctypes.data,self.error,len(self.error))
        if not self.h:raise RuntimeError(self.error.value.decode(errors='replace'))
        self.input=tuple(map(int,shapes[:4]));self.output=tuple(map(int,shapes[4:]));self.out=np.empty(self.output,'f')
    def run(self,x,repeat=1):
        """Returns a *borrowed* output overwritten by the next run; copy if it must outlive that call."""
        if not self.h or x.dtype!=np.float32 or x.shape!=self.input or not x.flags.c_contiguous or repeat<1:raise ValueError('invalid session, tensor or repeat')
        k=id(x)
        if k in self.buffers:ref,h=self.buffers.pop(k)
        else:
            if len(self.buffers)>=self.capacity:
                _,(_,last)=self.buffers.popitem(last=False);self._dropbuf(last)
            ref=x;h=self._newbuf(self.h,x.ctypes.data,self.out.ctypes.data,int(self.bind),self.error,len(self.error))
            if not h:raise RuntimeError(self.error.value.decode(errors='replace'))
        self.buffers[k]=(ref,h)
        if self._run(h,int(repeat),self.error,len(self.error)):raise RuntimeError(self.error.value.decode(errors='replace'))
        return self.out
    def end_profile(self):
        if self._profile(self.h,self.error,len(self.error)):raise RuntimeError(self.error.value.decode(errors='replace'))
        return Path(self.error.value.decode())
    def set_output(self,output):
        """Retarget an idle context. All previous OrtValues are released before their backing array changes."""
        if not self.h or output.shape!=self.output or output.dtype!=np.float32 or not output.flags.c_contiguous or not output.flags.writeable:raise ValueError('invalid shared output tensor')
        while self.buffers:
            _,(_,h)=self.buffers.popitem();self._dropbuf(h)
        self.out=output
    def close(self):
        if self.h:
            while self.buffers:
                _,(_,h)=self.buffers.popitem();self._dropbuf(h)
            self._free(self.h);self.h=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
