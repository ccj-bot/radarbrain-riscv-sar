"""Explicit host-worker placement for this K3 pipeline only. All model sessions still request eight A100 cores."""
import os
from threading import get_native_id

# image / gray / caller of the detector. Already-created EP threads are independent.
LAYOUTS={'shared':(None,None,None),'4-3-1':((0,1,2,3),(4,5,6),(7,)),
         '5-2-1':((0,1,2,3,4),(5,6),(7,)),'6-1-1':((0,1,2,3,4,5),(6,),(7,))}

def settings(name,default):
    if name not in LAYOUTS:raise ValueError('unknown host layout')
    masks=LAYOUTS[name]
    allowed=os.sched_getaffinity(0)
    if any(m and not set(m)<=allowed for m in masks):raise ValueError('requested host layout outside this caller’s CPU mask')
    return masks,(len(masks[0]) if masks[0] else default),(len(masks[1]) if masks[1] else default)

def enter_stage(mask,name,observed,lock):
    if mask:
        os.sched_setaffinity(0,mask)
        if os.sched_getaffinity(0)!=set(mask):raise RuntimeError('host affinity was not applied to '+name)
    with lock:observed[name]={'linux_tid':get_native_id(),'allowed_cpus':sorted(os.sched_getaffinity(0))}
