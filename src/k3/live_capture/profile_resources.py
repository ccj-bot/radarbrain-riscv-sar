"""Sample K3 process CPU and RSS alongside one finite capture; no change to the data path.

Usage: python3 profile_resources.py SESSION -- /root/k3-radar-live/run --session SESSION ...
The first <=1% and last >=99% of received frames and the post-capture drain are excluded.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def tree(pid):
    seen=set();todo=[pid]
    while todo:
        p=todo.pop()
        if p in seen:continue
        seen.add(p)
        try:todo.extend(map(int,Path(f'/proc/{p}/task/{p}/children').read_text().split()))
        except OSError:pass
    return seen


def snapshot(pid):
    groups={}
    for p in tree(pid):
        proc=Path(f'/proc/{p}')
        try:
            st=(proc/'stat').read_text().rsplit(')',1)[1].split()
            cmd=(proc/'cmdline').read_bytes().split(b'\0')
            name=next((tag for suffix,tag in ((b'/dca_segment_receiver','receiver'),(b'/capture.py','control'),
                       (b'/live.py','imaging_process')) if any(v.endswith(suffix) for v in cmd)),'other')
            # RSS for the tree is a sum; shared library pages can be counted in multiple processes.
            groups[name]=(p,int(st[11])+int(st[12]),int(st[21])*os.sysconf('SC_PAGE_SIZE')/1048576)
        except (OSError,ValueError,IndexError):pass
    return groups


def profile(session, command):
    hz=os.sysconf('SC_CLK_TCK');samples=[];success=False
    run=subprocess.Popen(command)
    prev={};prev_t=None
    try:
        while run.poll() is None:
            now=time.monotonic();current=snapshot(run.pid)
            if prev_t is not None:
                cores={k:(ticks-prev[k][1])/hz/(now-prev_t) for k,(p,ticks,_) in current.items()
                       if k in prev and prev[k][0]==p}
                rss={k:v[2] for k,v in current.items()}
                samples.append((now,cores,rss))
            prev=current;prev_t=now
            time.sleep(.2)
        success=run.returncode==0
    finally:
        if run.poll() is None:
            run.terminate();run.wait()
    if not success:raise SystemExit(run.returncode or 1)
    with (session/'radar/radar_segments.csv').open() as f: seg=list(csv.DictReader(f))
    margin=max(1,len(seg)//100)
    start=int(seg[margin]['last_receive_monotonic_ns'])*1e-9
    end=int(seg[-margin-1]['last_receive_monotonic_ns'])*1e-9
    # Both ends of each CPU difference must be within the measurement window.
    data=[row for old,row in zip(samples,samples[1:]) if old[0]>=start and row[0]<=end]
    if len(data)<3:raise ValueError('run is too short: use at least two seconds of ADC')
    out={'interval_s':.2,'window':'central 98% of incoming frame timestamps, before drain','samples':len(data),
         'online_cpus':os.cpu_count(),'cpu_unit':'one fully busy Linux logical CPU','rss_unit':'MiB, shared pages may repeat'}
    keys=sorted(set.intersection(*(set(c) for _,c,_ in data)))
    if 'receiver' not in keys:raise ValueError('could not sample UDP receiver throughout acquisition')
    out['mean_cores']={k:round(statistics.mean(c[k] for _,c,_ in data),3) for k in keys}
    out['mean_cores_sum']=round(sum(out['mean_cores'].values()),3)
    out['peak_rss_mib']={k:round(max(r[k] for _,_,r in data),1) for k in keys}
    out['peak_tree_rss_mib']=round(max(sum(r[k] for k in keys) for _,_,r in data),1)
    (session/'resource_profile.json').write_text(json.dumps(out,indent=2)+'\n')
    print('RESOURCE',session.name,json.dumps(out),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path);parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args();cmd=args.command[1:] if args.command[:1]==['--'] else args.command
    if not cmd:parser.error('missing command')
    profile(args.session,cmd)
