"""Check every channel for NaN/Inf, then pass possible detections through v5 NMS."""
import ctypes
from pathlib import Path
import numpy as np
from nms_native import decode_horizontal

class CheckedDecoder:
    def __init__(self,libpath):
        self.lib=ctypes.CDLL(str(Path(libpath).resolve()))
        self.lib.scan_rvv.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_float,ctypes.c_void_p]
        self.lib.scan_rvv.restype=ctypes.c_int
    def __call__(self,raw,conf=.2,iou=.7,max_det=300):
        if raw.ndim!=3 or raw.shape[0]!=1 or raw.dtype!=np.float32 or not raw.flags.c_contiguous:
            raise ValueError('expected contiguous float32 [1,C,N]')
        _,nc,n=raw.shape;ids=np.empty(n,np.int32)
        k=self.lib.scan_rvv(raw.ctypes.data,nc,n,conf,ids.ctypes.data)
        if k<0: raise ValueError('nonfinite model output or invalid channel count')
        if not k:return []
        # take maintains source-column order, including tied scores.
        return decode_horizontal(np.take(raw,ids[:k],axis=2),'yolo11',conf,iou,max_det)
