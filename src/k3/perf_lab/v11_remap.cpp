// CPU implementation of v1.1's *magnitude interpolation stage* (no FFT/gamma/HDMI simulation).
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include <omp.h>
#include <riscv_vector.h>
namespace {
struct IQPlan{int na,nr,nt;bool rvv_ready=false;std::vector<uint64_t> meta,desc;};
inline uint64_t make_desc(uint64_t u,int na,int vq,int scale){
    if(!(u>>63))return 0;
    int32_t si=int32_t((u>>45)&0x3ffff);if(si&0x20000)si-=0x40000;
    int ar=(u>>35)&1023,tr=(u>>19)&65535;
    int64_t prod=int64_t(si)*vq*scale;
    constexpr int64_t den=int64_t(1)<<31;
    int64_t fl=prod>=0?prod/den:-((-prod+den-1)/den),frac=prod-fl*den;
    int aq=int(na/2+fl);if(aq<0||aq>=na-1)return 0;
    uint64_t t=std::min<int64_t>(65536,(frac+16384)>>15);
    auto qw=[](uint64_t val){return std::min<uint64_t>(1023,(val+2097152)>>22);};
    return (uint64_t(aq)<<50)|(uint64_t(ar)<<40)|(qw((65536-t)*(65536-tr))<<30)|
           (qw((65536-t)*tr)<<20)|(qw(t*(65536-tr))<<10)|qw(t*tr);
}
inline uint16_t sample(uint64_t d,const uint16_t* mag,int na,int nr){
    if(!d)return 0;
    int q=(d>>50)&1023,r=(d>>40)&1023;
    if(r>=nr||q>=na)return 0;
    const uint16_t* a=mag+size_t(q)*nr+r;
    uint32_t sum=((d>>30)&1023)*uint32_t(a[0]);
    if(r+1<nr)sum+=((d>>20)&1023)*uint32_t(a[1]);
    if(q+1<na){sum+=((d>>10)&1023)*uint32_t(a[nr]);if(r+1<nr)sum+=(d&1023)*uint32_t(a[nr+1]);}
    return uint16_t(std::min<uint32_t>(65535,sum>>10));
}
}
extern "C" void* v11_create(const uint64_t* meta,int pixels,int na,int nr,int nt){
    if(!meta||pixels<1||na<2||na>1024||nr<2||nr>1024||nt<1)return nullptr;
    try{auto p=std::make_unique<IQPlan>();p->na=na;p->nr=nr;p->nt=nt;p->meta.assign(meta,meta+pixels);p->desc.resize(pixels);return p.release();}catch(...){return nullptr;}
}
extern "C" void v11_free(void* h){delete static_cast<IQPlan*>(h);}
extern "C" int v11_speed(void* h,int vq,int scale,uint64_t* export_desc){
    if(vq<0||vq>511||scale<0||int64_t(vq)*scale>=(1<<24))return -1;
    auto& p=*static_cast<IQPlan*>(h);int n=int(p.desc.size());
    int edge=0;
    #pragma omp parallel for num_threads(p.nt) schedule(static) reduction(|:edge)
    for(int i=0;i<n;i++){
        uint64_t d=make_desc(p.meta[i],p.na,vq,scale);p.desc[i]=d;
        if(d&&((d>>40)&1023)>=uint32_t(p.nr-1))edge=1;
    }
    p.rvv_ready=p.nr==1024&&!edge;
    if(export_desc)std::copy(p.desc.begin(),p.desc.end(),export_desc);
    return 0;
}
extern "C" int v11_apply_rvv(const void* h,const uint16_t* mag,void* out,const uint8_t* gray){
    const auto& p=*static_cast<const IQPlan*>(h);int n=int(p.desc.size());
    if(!p.rvv_ready){
        #pragma omp parallel for num_threads(p.nt) schedule(static)
        for(int i=0;i<n;i++){auto v=sample(p.desc[i],mag,p.na,p.nr);if(gray)static_cast<uint8_t*>(out)[i]=gray[v];else static_cast<uint16_t*>(out)[i]=v;}
        return 0;
    }
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int start=0;start<n;start+=512){
        int end=std::min(n,start+512);
        for(int i=start;i<end;){
            size_t vl=__riscv_vsetvl_e32m2(end-i);
            auto d=__riscv_vle64_v_u64m4(p.desc.data()+i,vl);
            auto off=__riscv_vsll_vx_u32m2(__riscv_vnsrl_wx_u32m2(d,40,vl),1,vl);
            auto weight=[&](unsigned bits){return __riscv_vncvt_x_x_w_u16m1(__riscv_vand_vx_u32m2(__riscv_vnsrl_wx_u32m2(d,bits,vl),1023,vl),vl);};
            auto px=[&](int add){return __riscv_vluxei32_v_u16m1(mag+add,off,vl);};
            auto z=__riscv_vwmulu_vv_u32m2(px(0),weight(30),vl);
            z=__riscv_vwmaccu_vv_u32m2(z,px(1),weight(20),vl);
            z=__riscv_vwmaccu_vv_u32m2(z,px(1024),weight(10),vl);
            z=__riscv_vwmaccu_vv_u32m2(z,px(1025),weight(0),vl);
            auto result=__riscv_vncvt_x_x_w_u16m1(__riscv_vminu_vx_u32m2(__riscv_vsrl_vx_u32m2(z,10,vl),65535,vl),vl);
            if(gray)__riscv_vse8_v_u8mf2(static_cast<uint8_t*>(out)+i,__riscv_vluxei16_v_u8mf2(gray,result,vl),vl);
            else __riscv_vse16_v_u16m1(static_cast<uint16_t*>(out)+i,result,vl);
            i+=int(vl);
        }
    }
    return 1;
}
extern "C" int v11_apply(const void* h,const uint16_t* mag,uint16_t* out,int vq,int scale,int recalc){
    if(vq<0||vq>511||scale<0||int64_t(vq)*scale>=(1<<24))return -1;
    const auto& p=*static_cast<const IQPlan*>(h);int n=int(p.desc.size());
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int i=0;i<n;i++){
        auto d=recalc?make_desc(p.meta[i],p.na,vq,scale):p.desc[i];out[i]=sample(d,mag,p.na,p.nr);
    }
    return 0;
}
