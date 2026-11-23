"""One optional display writer with a bounded waiting queue. Rendering/saving owns its frame until completion."""
from collections import Counter,deque
from threading import Condition,Thread

class PreviewSink:
    def __init__(self,writer,policy='all'):
        if policy not in ('all','latest') or not callable(writer):raise ValueError('invalid preview sink')
        self.writer=writer;self.policy=policy;self.cv=Condition();self.pending=deque();self.closed=False;self.err=None;self.count=Counter()
        self.th=Thread(target=self._run,name='k3-display');self.th.start()
    def check(self):
        if self.err is not None:raise RuntimeError('display writer failed') from self.err
    def offer(self,item):
        with self.cv:
            self.check()
            if self.closed:raise RuntimeError('display writer closed')
            if self.policy=='all':
                self.cv.wait_for(lambda:not self.pending or self.err is not None or self.closed);self.check()
                if self.closed:raise RuntimeError('display writer closed')
            elif self.pending:self.pending.popleft();self.count['pending_previews_replaced']+=1
            self.count['requested']+=1;self.pending.append(item);self.cv.notify_all()
    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.pending or self.closed)
                if not self.pending:return
                item=self.pending.popleft();self.cv.notify_all()
            try:self.writer(item)
            except BaseException as e:
                with self.cv:self.err=e;self.cv.notify_all()
                return
            with self.cv:self.count['written']+=1
    def close(self):
        with self.cv:self.closed=True;self.cv.notify_all()
        self.th.join();self.check()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
