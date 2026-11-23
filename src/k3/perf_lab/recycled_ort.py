"""Optional local process isolation for the installed EP. One inference at a time; rotate only between completed calls."""
import multiprocessing as mp
import os,time,traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from threading import Lock
import numpy as np

def channel_recv(pipe,timeout):
    if not pipe.poll(timeout):raise TimeoutError('local inference process did not respond')
    kind,data=pipe.recv()
    if kind=='error':raise RuntimeError(data)
    return kind,data

def _serve(pipe,model,library,config):
    from native_ort import NativeOrt
    shm=[];net=None;xs=[];y=None
    try:
        net=NativeOrt(library,model,capacity=6)
        if config is None:
            pipe.send(('shape',(net.input,net.output)));kind,config=channel_recv(pipe,45)
            if kind!='attach':raise ValueError('shared buffer descriptor missing')
        if (tuple(config['input']),tuple(config['output']))!=(net.input,net.output):raise ValueError('wrong model for shared arena')
        for name in config['inputs']:
            s=SharedMemory(name,create=False);shm.append(s);xs.append(np.ndarray(net.input,'f',buffer=s.buf))
        s=SharedMemory(config['output_name'],create=False);shm.append(s);y=np.ndarray(net.output,'f',buffer=s.buf)
        # Optional synthetic warm-up uses the child's PRIVATE output; a standby
        # cannot overwrite an in-flight result in the shared output slot.
        nw=int(config['warmups'])
        if nw:
            scratch=np.full(net.input,np.float32(114)/np.float32(255),'f')
            for _ in range(nw):net.run(scratch)
            del scratch
        net.set_output(y)
        pipe.send(('ready',os.getpid()))
        while True:
            kind,v=pipe.recv()
            if kind=='quit':break
            if kind!='run' or not 0<=v<len(xs):raise ValueError('bad local request')
            net.run(xs[v]);pipe.send(('complete',None))
    except EOFError:pass
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except (EOFError,BrokenPipeError):pass
    finally:
        if net:net.close()
        xs.clear();y=None
        for s in shm:s.close()
        pipe.close()

class RecycledOrt:
    """Bound the number of provider calls per process while keeping an active model available.

    Slots from new_input() are borrowed by the caller until the wrapper is closed.
    A standby loads in the background; the active worker can continue until it is ready.
    If startup exceeds the explicit overrun limit, wait and expose that delay.
    """
    def __init__(self,model,library,period=4096,lead=128,slots=4,warmups=1):
        if slots<1 or slots>12 or not 4<=lead<period or not 0<=warmups<=5:raise ValueError('invalid retirement or arena policy')
        self.ctx=mp.get_context('spawn');self.model=Path(model);self.library=Path(library);self.period=period;self.lead=lead;self.slots=slots
        self.pool=ThreadPoolExecutor(1,thread_name_prefix='k3-model-lifetime');self.lock=Lock();self.pids=set();self.shm=[];self.arrays=[];self.ids={}
        self.next_input=1;self.used=self.calls=self.swaps=self.fallback_copies=0;self.events=deque(maxlen=128);self.pending=None;self.retiring=None;self.closed=False;self.max_overrun=0
        self.active=None;self.cfg=None;self.warmups=warmups
        try:self.active=self._spawn(None)
        except BaseException:self.close();raise
    def _array(self,shape):
        s=SharedMemory(create=True,size=int(np.prod(shape))*4);self.shm.append(s);return s.name,np.ndarray(shape,'f',buffer=s.buf)
    def _spawn(self,cfg):
        t=time.monotonic();p,c=self.ctx.Pipe();proc=self.ctx.Process(target=_serve,args=(c,self.model,self.library,cfg),name='k3-local-ep')
        try:
            proc.start();c.close()
            with self.lock:self.pids.add(proc.pid)
            if cfg is None:
                k,shape=channel_recv(p,45)
                if k!='shape':raise RuntimeError('missing model shape')
                self.input,self.output=tuple(shape[0]),tuple(shape[1]);names=[]
                for i in range(self.slots+1):
                    n,x=self._array(self.input);names.append(n);self.arrays.append(x);self.ids[id(x)]=i
                n,self.out=self._array(self.output);self.cfg={'input':self.input,'output':self.output,'inputs':names,'output_name':n,'warmups':self.warmups}
                p.send(('attach',self.cfg))
            kind,pid=channel_recv(p,45)
            if kind!='ready' or pid!=proc.pid:raise RuntimeError('failed local readiness check')
            return proc,p,(time.monotonic()-t)*1000
        except BaseException:
            if proc.pid and proc.is_alive():proc.terminate();proc.join(6)
            with self.lock:self.pids.discard(proc.pid)
            p.close();c.close();raise
    def _retire(self,worker):
        proc,pipe,_=worker
        try:
            if proc.is_alive():pipe.send(('quit',None))
        except (EOFError,BrokenPipeError):pass
        finally:
            pipe.close();proc.join(8)
            if proc.is_alive():proc.terminate();proc.join(6)
            with self.lock:self.pids.discard(proc.pid)
            if proc.is_alive():raise RuntimeError('local retired worker did not exit')
    def new_input(self):
        if self.closed:raise RuntimeError('closed')
        if self.next_input>self.slots:return np.empty(self.input,'f')
        x=self.arrays[self.next_input];self.next_input+=1;return x
    def run(self,x):
        if self.closed or x.shape!=self.input or x.dtype!=np.float32 or not x.flags.c_contiguous:raise ValueError('closed or incompatible tensor')
        if self.retiring is not None and self.retiring.done():self.retiring.result();self.retiring=None
        if self.pending is None and self.used>=self.period-self.lead:self.pending=self.pool.submit(self._spawn,self.cfg)
        if self.pending is not None and self.used>=self.period and (self.pending.done() or self.used>=self.period+self.lead):
            t=time.monotonic();next_worker=self.pending.result(timeout=50);old=self.active;self.active=next_worker;self.pending=None
            self.max_overrun=max(self.max_overrun,self.used-self.period);self.swaps+=1
            self.events.append({'after_calls':self.calls,'old_pid':old[0].pid,'new_pid':next_worker[0].pid,'prior_calls':self.used,'standby_load_ms':next_worker[2],'wait_for_ready_ms':1000*(time.monotonic()-t),'overlap_memory':self.memory()})
            self.used=0;self.retiring=self.pool.submit(self._retire,old)
        i=self.ids.get(id(x),0)
        if self.arrays[i] is not x:np.copyto(self.arrays[0],x);i=0;self.fallback_copies+=1
        _,p,_=self.active;p.send(('run',i));kind,_=channel_recv(p,15)
        if kind!='complete':raise RuntimeError('bad inference reply')
        self.used+=1;self.calls+=1;return self.out
    def stats(self):
        with self.lock:pids=sorted(self.pids)
        return {'active_or_retiring_pids':pids,'period_frames':self.period,'standby_lead_frames':self.lead,'private_warmups_per_started_worker':self.warmups,'calls':self.calls,'swaps':self.swaps,'longest_overrun_frames':self.max_overrun,
                'arena_bytes':sum(s.size for s in self.shm),'external_input_copies':self.fallback_copies,'recent_switches':list(self.events)}
    def memory(self):
        with self.lock:pids=[os.getpid(),*self.pids]
        items={}
        for pid in pids:
            v={}
            try:
                for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
                    k,_,s=line.partition(':')
                    if k in ('Pss','Rss','Private_Dirty'):v[k]=int(s.split()[0])
            except (OSError,ValueError):continue
            items[str(pid)]=v
        return {'pids':items,'sum_pss_KiB':sum(q.get('Pss',0) for q in items.values()),'sum_private_dirty_KiB':sum(q.get('Private_Dirty',0) for q in items.values())}
    def close(self):
        if self.closed:return
        self.closed=True;error=None
        for job in (self.retiring,self.pending):
            if job is not None:
                try:
                    result=job.result(timeout=50)
                    if result is not None:self._retire(result)
                except BaseException as e:error=e
        if self.active is not None:
            try:self._retire(self.active)
            except BaseException as e:error=e
        self.pool.shutdown(wait=True);self.arrays.clear();self.out=None
        for s in self.shm:s.close();s.unlink()
        self.shm.clear()
        if error is not None:raise error
