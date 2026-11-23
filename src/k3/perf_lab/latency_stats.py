"""Exact samples for short runs, bounded quantiles for long-running frame replay."""
import collections
import numpy as np

def pct(v):
    if not v:return {}
    p=np.percentile(v,[50,90,95,99,100]);return dict(zip(('p50','p90','p95','p99','max'),map(float,p)))
class Latency:
    """Bounded telemetry for sustained runs: 0.05 ms bins, explicit overflow and true maximum."""
    def __init__(self,exact):
        self.raw=[] if exact else None;self.hist=None if exact else np.zeros(40001,'i8')
        self.n=0;self.maximum=0.;self.tail=collections.deque(maxlen=600)
    def append(self,v):
        self.n+=1;self.maximum=max(self.maximum,v);self.tail.append(v)
        if self.raw is not None:self.raw.append(v)
        else:self.hist[min(40000,max(0,int(v*20)))]+=1
    def stats(self):
        if self.raw is not None:return pct(self.raw)
        if not self.n:return {}
        c=np.cumsum(self.hist)
        q={k:float(np.searchsorted(c,int(np.ceil(self.n*p))))/20 for k,p in [('p50',.50),('p90',.9),('p95',.95),('p99',.99)]}
        q.update(max=self.maximum,at_least_2000ms=int(self.hist[-1]));return q
