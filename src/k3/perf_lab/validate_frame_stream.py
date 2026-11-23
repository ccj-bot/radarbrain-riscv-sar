"""Deterministically force overflow, failure and drain; can run without a K3, weights or sensor."""
import threading
from frame_stream import Work,DetectorStream

def main():
    def exercise(policy):
        first=threading.Event();release=threading.Event();received=[];reads=[]
        class D:
            def detect(self,slot,plan):
                if plan==0:
                    first.set()
                    if not release.wait(5):raise RuntimeError('ownership validation timed out')
                reads.append((plan,slot['id']));return [slot['id']],(0.,0.)
        d=D()
        def offer(s,i):
            def make(slot):
                slot['id']=i;return Work(d,slot,i)
            return s.submit(i,make)
        s=DetectorStream(lambda i,b,ms,m:received.append((i,b[0])),2,policy)
        try:
            assert offer(s,0) and first.wait(5) and offer(s,1)
            assert offer(s,2)==(policy=='replace_oldest')
        finally:release.set();counts=s.close()
        ids=[0,2] if policy=='replace_oldest' else [0,1]
        assert received==[(i,i) for i in ids]==reads and counts['completed']==2
        assert counts['replaced_pending' if policy=='replace_oldest' else 'incoming_dropped']==1
    exercise('replace_oldest');exercise('drop_new')
    class Broken:
        def detect(self,x,p):raise ArithmeticError('deliberate model error')
    s=DetectorStream(lambda *x:None,1)
    try:s.submit(0,lambda slot:(_ for _ in ()).throw(ValueError('deliberate source error')))
    except ValueError:pass
    else:raise AssertionError('prepare error swallowed')
    s.submit(1,lambda buf:Work(Broken(),None,None))
    try:s.close()
    except RuntimeError as e:assert isinstance(e.__cause__,ArithmeticError)
    else:raise AssertionError('worker error swallowed')
    print('slot ownership, both overflow policies, prepare failure recovery, worker failure propagation and drain passed')
if __name__=='__main__':main()
