"""Export ONNX activation-graph metadata only. No weights, attributes or raw tensors are written.

For a host with the onnx Python package: python describe_onnx_topology.py MODEL NEW_JSON
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

def summarize(path):
    import onnx
    g=onnx.load(str(path),load_external_data=False).graph
    def vi(v):
        t=v.type.tensor_type
        return {'name':v.name,'dtype':t.elem_type,'shape':[
            d.dim_value if d.HasField('dim_value') else d.dim_param for d in t.shape.dim]}
    inputs=[vi(v) for v in g.input]; outputs=[vi(v) for v in g.output]
    weights={t.name for t in g.initializer}
    active=({o for n in g.node for o in n.output}|{v['name'] for v in inputs})-weights
    nodes=[{'name':n.name,'domain':n.domain,'op':n.op_type,'inputs':[x for x in n.input if x in active],
            'outputs':list(n.output)} for n in g.node]
    return {'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'inputs':inputs,'outputs':outputs,
            'nodes':nodes,'counts':dict(Counter(n['op'] for n in nodes))}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('model',type=Path);ap.add_argument('new_json',type=Path)
    a=ap.parse_args();result=summarize(a.model)
    with a.new_json.open('x',encoding='utf8') as f:json.dump(result,f,separators=(',',':'),ensure_ascii=False)
