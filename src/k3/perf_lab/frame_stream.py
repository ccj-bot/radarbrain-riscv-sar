"""Bounded single-producer stream. Input preparation finishes inside submit(); a prepared slot belongs
to the single inference worker until the result callback returns. No sensor, polling or cached predictions.
"""
from collections import Counter,deque
from dataclasses import dataclass
from threading import Condition,Lock,Thread
import time

@dataclass
class Work:
    detector:object
    tensor:object
    plan:object
    metadata:object=None

class DetectorStream:
    def __init__(self,on_result,slots=3,policy='block'):
        if not callable(on_result) or slots<1 or policy not in ('block','drop_new','replace_oldest'):raise ValueError('invalid stream settings')
        self.result=on_result;self.policy=policy;self.slots=[{} for _ in range(slots)]
        self.cv=Condition();self.producer=Lock();self.free=deque(range(slots));self.ready=deque();self.closed=False;self.error=None
        self.count=Counter();self.max_ready=0
        self.thread=Thread(target=self._run,name='k3-detect');self.thread.start()
    def _failure(self):
        if self.error is not None:raise RuntimeError('inference stream failed') from self.error
    def submit(self,frame_id,prepare,arrival=None):
        """prepare(slot_dict) returns Work. At return the acquisition caller may reuse its source buffer.

        block: wait for a free slot (offline). drop_new: discard incoming on overflow.
        replace_oldest: replace only a pending frame, never the one being inferred; drop incoming if none can be replaced.
        """
        due=time.monotonic() if arrival is None else float(arrival)
        with self.producer:
            with self.cv:
                self._failure()
                if self.closed:raise RuntimeError('stream closed')
                self.count['submitted']+=1
                if self.policy=='block':
                    self.cv.wait_for(lambda:self.free or self.closed or self.error is not None);self._failure()
                    if self.closed:raise RuntimeError('stream closed')
                if self.free:slot=self.free.popleft()
                elif self.policy=='replace_oldest' and self.ready:
                    slot,*_=self.ready.popleft();self.count['replaced_pending']+=1
                else:self.count['incoming_dropped']+=1;return False
            start=time.monotonic()
            try:
                work=prepare(self.slots[slot])
                if not isinstance(work,Work):raise TypeError('prepare must return Work')
            except BaseException:
                with self.cv:self.free.append(slot);self.count['prepare_errors']+=1;self.cv.notify_all()
                raise
            with self.cv:
                if self.error is not None:self.free.append(slot);self.cv.notify_all();self._failure()
                self.ready.append((slot,frame_id,due,start,time.monotonic(),work))
                self.count['prepared']+=1;self.max_ready=max(self.max_ready,len(self.ready));self.cv.notify_all()
            return True
    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.ready or self.closed)
                if not self.ready:return
                slot,i,due,start,prepared,w=self.ready.popleft()
            try:
                run=time.monotonic();boxes,(net,post)=w.detector.detect(w.tensor,w.plan);done=time.monotonic()
                timing={'read_prepare_ms':1000*(prepared-start),'queue_ms':1000*(run-prepared),'network_ms':net,'decode_ms':post,
                        'arrival_to_boxes_ms':1000*(done-due),'source_to_boxes_ms':1000*(done-start)}
                self.result(i,boxes,timing,w.metadata)
            except BaseException as err:
                with self.cv:
                    self.error=err;self.count['inference_or_callback_errors']+=1;self.free.append(slot)
                    while self.ready:self.free.append(self.ready.popleft()[0]);self.count['cancelled_after_error']+=1
                    self.cv.notify_all()
                return
            with self.cv:self.count['completed']+=1;self.free.append(slot);self.cv.notify_all()
    def close(self):
        """Drain accepted work and propagate worker errors. The producer must stop submitting to close."""
        with self.producer:
            with self.cv:self.closed=True;self.cv.notify_all()
        self.thread.join();self._failure();return {**self.count,'max_pending':self.max_ready,'slots':len(self.slots),'policy':self.policy}
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
