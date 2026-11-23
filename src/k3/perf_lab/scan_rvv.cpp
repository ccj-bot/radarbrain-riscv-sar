// Strict finite check and score prefilter; final suppression stays in v5.
#include <riscv_vector.h>
#include <cstdint>
extern "C" int scan_rvv(const float* raw,int ch,int cols,float threshold,int* ids) {
    if(ch<5||cols<0)return -2;
    int kept=0;
    for(int i=0;i<cols;){
        size_t n=__riscv_vsetvl_e32m4(cols-i);
        auto invalid=__riscv_vmclr_m_b8(n);
        auto scores=__riscv_vfmv_v_f_f32m4(-__builtin_inff(),n);
        for(int c=0;c<ch;c++){
            auto v=__riscv_vle32_v_f32m4(raw+size_t(c)*cols+i,n);
            auto bits=__riscv_vreinterpret_v_f32m4_u32m4(v);
            auto ab=__riscv_vand_vx_u32m4(bits,0x7fffffffU,n);
            invalid=__riscv_vmor_mm_b8(invalid,__riscv_vmsgeu_vx_u32m4_b8(ab,0x7f800000U,n),n);
            if(c>=4)scores=__riscv_vfmax_vv_f32m4(scores,v,n);
        }
        if(__riscv_vfirst_m_b8(invalid,n)>=0)return -1;
        auto mask=__riscv_vmfgt_vf_f32m4_b8(scores,threshold,n);
        size_t k=__riscv_vcpop_m_b8(mask,n);
        if(k){
            auto ix=__riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(n),i,n);
            auto packed=__riscv_vcompress_vm_u32m4(ix,mask,n);
            __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t*>(ids+kept),packed,k);
            kept+=int(k);
        }
        i+=int(n);
    }
    return kept;
}
// Class-head output is [1,C,N]. Check every score while discovering the three
// FPN levels with an above-threshold score. A level with none cannot emit a box.
extern "C" int scan_class_levels(const float* scores,int ch,int cols,const int* ends,float threshold){
    if(!scores||!ends||ch<1||cols<3||ends[0]<1||ends[1]<=ends[0]||ends[2]!=cols||ends[1]>=cols)return -2;
    int mask=0;for(int k=0;k<3;k++){
        int begin=k?ends[k-1]:0,end=ends[k];bool any=false;
        for(int c=0;c<ch;c++)for(int i=begin;i<end;){
            size_t vl=__riscv_vsetvl_e32m4(end-i);auto f=__riscv_vle32_v_f32m4(scores+size_t(c)*cols+i,vl);
            auto bits=__riscv_vand_vx_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(f),0x7fffffffU,vl);
            if(__riscv_vfirst_m_b8(__riscv_vmsgeu_vx_u32m4_b8(bits,0x7f800000U,vl),vl)>=0)return -1;
            if(!any&&__riscv_vfirst_m_b8(__riscv_vmfgt_vf_f32m4_b8(f,threshold,vl),vl)>=0)any=true;
            i+=int(vl);
        }
        if(any)mask|=1<<k;
    }
    return mask;
}
extern "C" int scan_class_indices(const float* scores,int ch,int cols,const int* ends,float threshold,int* ids,int* outmask){
    if(!scores||!ends||!ids||!outmask||ch<1||ends[0]<1||ends[1]<=ends[0]||ends[2]!=cols||ends[1]>=cols)return -2;
    int mask=0,kept=0;
    for(int j=0;j<3;j++)for(int i=j?ends[j-1]:0;i<ends[j];){
        size_t vl=__riscv_vsetvl_e32m4(ends[j]-i);auto invalid=__riscv_vmclr_m_b8(vl);auto vmax=__riscv_vfmv_v_f_f32m4(-__builtin_inff(),vl);
        for(int c=0;c<ch;c++){
            auto v=__riscv_vle32_v_f32m4(scores+size_t(c)*cols+i,vl);auto u=__riscv_vand_vx_u32m4(__riscv_vreinterpret_v_f32m4_u32m4(v),0x7fffffffU,vl);
            invalid=__riscv_vmor_mm_b8(invalid,__riscv_vmsgeu_vx_u32m4_b8(u,0x7f800000U,vl),vl);vmax=__riscv_vfmax_vv_f32m4(vmax,v,vl);
        }
        if(__riscv_vfirst_m_b8(invalid,vl)>=0)return -1;
        auto good=__riscv_vmfgt_vf_f32m4_b8(vmax,threshold,vl);size_t n=__riscv_vcpop_m_b8(good,vl);
        if(n){mask|=1<<j;auto ix=__riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl),i,vl);
            __riscv_vse32_v_u32m4(reinterpret_cast<uint32_t*>(ids+kept),__riscv_vcompress_vm_u32m4(ix,good,vl),n);kept+=int(n);}
        i+=int(vl);
    }
    *outmask=mask;return kept;
}
