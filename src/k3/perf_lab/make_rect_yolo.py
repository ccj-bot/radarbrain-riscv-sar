"""Retarget only shape constants and anchor grids of the frozen 640x640 graph (no retraining)."""
import argparse,hashlib
from pathlib import Path
import numpy as np
BASE_SHA='cb243c62ce53e01e5bc592e3acb17f47cb5af466a62b308db2232af005bfa549'
def schema():
    try:from onnx import onnx_ml_pb2 as pb
    except ImportError:import onnx_ml_pb2 as pb
    return pb
def grids(h,w):
    loc=[];ss=[]
    for s in (8,16,32):
        y,x=np.mgrid[:h//s,:w//s];loc.append(np.stack([x.ravel(),y.ravel()]).astype('<f4')+.5);ss.append(np.full(x.size,s,'<f4'))
    return np.concatenate(loc,axis=1)[None],np.concatenate(ss)[None]
def convert(src,out,h,w):
    if any(n<64 or n>640 or n%32 for n in (h,w)):raise ValueError('expected multiples of 32, between 64 and 640')
    if out.exists():raise FileExistsError(out)
    dat=src.read_bytes()
    if hashlib.sha256(dat).hexdigest()!=BASE_SHA:raise ValueError('unexpected source model')
    pb=schema();m=pb.ModelProto();m.ParseFromString(dat);g=m.graph
    if len(g.input)!=1 or len(g.output)!=1:raise ValueError('unexpected graph')
    tensor={t.name:t for t in g.initializer}
    def replace(name,old,new):
        t=tensor[name];old=np.asarray(old);new=np.ascontiguousarray(new,dtype=old.dtype)
        if t.data_type==pb.TensorProto.INT64:
            v=np.frombuffer(t.raw_data,'<i8') if t.raw_data else np.array(t.int64_data,'<i8')
        elif t.data_type==pb.TensorProto.FLOAT:
            v=np.frombuffer(t.raw_data,'<f4') if t.raw_data else np.array(t.float_data,'<f4')
        else:raise ValueError(t.data_type)
        if not np.array_equal(v.reshape(tuple(t.dims)),old):raise ValueError('constant mismatch: '+name)
        del t.dims[:];t.dims.extend(new.shape);t.ClearField('int64_data');t.ClearField('float_data');t.raw_data=new.tobytes()
    att='/model/model.10/m/m.0/attn/'
    head='/model/model.23/'
    xy,ss=grids(h,w);xy0,ss0=grids(640,640);n=xy.shape[-1]
    replace(att+'Constant_output_0',np.array([1,4,128,400],'<i8'),[1,4,128,(h//32)*(w//32)])
    for key in ('PPQ_Variable_5','PPQ_Variable_6'):
        replace(key,np.array([1,256,20,20],'<i8'),[1,256,h//32,w//32])
    replace(head+'dfl/Constant_output_0',np.array([1,4,16,8400],'<i8'),[1,4,16,n])
    replace(head+'dfl/Constant_1_output_0',np.array([1,4,8400],'<i8'),[1,4,n])
    for name in ('Constant_12_output_0','Constant_13_output_0'):replace(head+name,xy0,xy)
    replace(head+'Constant_15_output_0',ss0,ss)
    dims=g.input[0].type.tensor_type.shape.dim;dims[2].dim_value=h;dims[3].dim_value=w
    g.output[0].type.tensor_type.shape.dim[2].dim_value=n
    del g.value_info[:] # stale vendor shape annotations; runtime infers intermediate shapes for this rectangle.
    out.write_bytes(m.SerializeToString())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--height',type=int,default=640);p.add_argument('--width',type=int,required=True);a=p.parse_args()
    convert(a.source,a.output,a.height,a.width)
