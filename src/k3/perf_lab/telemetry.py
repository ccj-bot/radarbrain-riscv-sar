"""Read-only sampler. CPU busy ticks measure scheduling time, not vector/IME utilization."""
import ctypes,os,sys,time
from pathlib import Path

class Monitor:
    def __init__(self,memory_detail=False):
        self.thermal=[(p.parent.joinpath('type').read_text().strip(),p) for p in Path('/sys/class/thermal').glob('thermal_zone*/temp')]
        self.freq=list(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_cur_freq'))
        self.fans=list(Path('/sys/class/hwmon').glob('hwmon*/fan*_input'))
        self.prior=self.ticks()
        self.memory_detail=memory_detail
        if memory_detail:
            class Mall(ctypes.Structure):
                _fields_=[(s,ctypes.c_size_t) for s in 'arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost'.split()]
            self.mall=getattr(ctypes.CDLL(None),'mallinfo2',None)
            if self.mall:self.mall.argtypes=[];self.mall.restype=Mall
    @staticmethod
    def ticks():
        out={}
        for line in Path('/proc/stat').read_text().splitlines():
            key,*vals=line.split()
            if key.startswith('cpu') and key[3:].isdigit():
                v=list(map(int,vals[:8]));out[int(key[3:])]=(sum(v),v[3]+v[4])
        return out
    def read(self):
        now=self.ticks();util={}
        for k,group in [('X100',range(8)),('A100',range(8,16))]:
            total=sum(now[i][0]-self.prior[i][0] for i in group);idle=sum(now[i][1]-self.prior[i][1] for i in group)
            util[k]=(total-idle)/max(1,total)
        self.prior=now
        tmp={k:int(p.read_text())/1000 for k,p in self.thermal};freq={p.parent.name:int(p.read_text()) for p in self.freq}
        rss=next((int(l.split()[1]) for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:')),None)
        fans={p.parent.name+'/'+p.name:int(p.read_text()) for p in self.fans}
        report={'unix_s':time.time(),'temp_C':tmp,'freq_khz':freq,'fan_rpm':fans,'busy_fraction':util,'parent_rss_kib':rss}
        if self.memory_detail:
            mem={}
            for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
                k,_,val=line.partition(':')
                if k in ('Private_Dirty','Anonymous','Pss','Swap'):mem[k+'_KiB']=int(val.split()[0])
            mem['python_allocated_blocks']=sys.getallocatedblocks()
            if self.mall:
                v=self.mall();mem.update(glibc_live_B=v.uordblks,glibc_free_B=v.fordblks,glibc_mmap_B=v.hblkhd)
            report['memory_detail']=mem
        return report
