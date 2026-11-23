// Oversampled inverse and preverified short fractional-delay stencils.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>
#include <fftw3.h>
#include <omp.h>
#include <riscv_vector.h>
namespace {
struct Z{float r,i;};
using Buf=std::unique_ptr<Z,decltype(&fftwf_free)>;
struct Scratch{
    Buf a,b;Scratch(int n,int t):a(static_cast<Z*>(fftwf_malloc(sizeof(Z)*n)),fftwf_free),b(static_cast<Z*>(fftwf_malloc(sizeof(Z)*(n+t))),fftwf_free){}
};
struct Plan{
    int n,l,nk,nx,ny,t,threads;std::vector<int32_t> freq;std::vector<uint32_t> start;std::vector<float> weights;std::vector<Scratch> s;fftwf_plan fft=nullptr;
    ~Plan(){if(fft)fftwf_destroy_plan(fft);}
};
fftwf_complex* fp(Z* x){return reinterpret_cast<fftwf_complex*>(x);}
}
extern "C" void* inv_create(int n,int l,int nk,int nx,int ny,int taps,int threads,const int32_t* fk,const int32_t* starts,const float* weights){
    if(!fk||!starts||!weights||n<l||l<taps||l>(1<<24)||nk<1||nk>l||nx<1||ny<1||taps<2||threads<1)return nullptr;
    try{
        auto p=std::make_unique<Plan>();p->n=n;p->l=l;p->nk=nk;p->nx=nx;p->ny=ny;p->t=taps;p->threads=threads;p->freq.assign(fk,fk+nk);
        for(auto v:p->freq)if(v<0||v>=l)return nullptr;
        for(int j=0;j<nx;j++){if(starts[j]<0||starts[j]>=l)return nullptr;p->start.push_back(uint32_t(starts[j])*8);}
        p->weights.assign(weights,weights+size_t(taps)*nx);for(auto& v:p->weights)v/=float(n);
        for(int i=0;i<threads;i++){p->s.emplace_back(l,taps);if(!p->s.back().a||!p->s.back().b)return nullptr;}
        if(!fftwf_init_threads())return nullptr;
        int old=fftwf_planner_nthreads();fftwf_plan_with_nthreads(1);auto& s=p->s[0];
        p->fft=fftwf_plan_dft_1d(l,fp(s.a.get()),fp(s.b.get()),FFTW_BACKWARD,FFTW_ESTIMATE);
        fftwf_plan_with_nthreads(old);return p->fft?p.release():nullptr;
    }catch(...){return nullptr;}
}
extern "C" void inv_free(void* p){delete static_cast<Plan*>(p);}
extern "C" void inv_execute(void* handle,const Z* corrected,Z* output){
    auto& p=*static_cast<Plan*>(handle);
    #pragma omp parallel num_threads(p.threads)
    {
        auto& s=p.s[omp_get_thread_num()];auto a=s.a.get();auto b=s.b.get();
        #pragma omp for schedule(static)
        for(int y=0;y<p.ny;y++){
            std::fill_n(a,p.l,Z{0,0});
            for(int k=0;k<p.nk;k++)a[p.freq[k]]=corrected[size_t(k)*p.ny+y];
            fftwf_execute_dft(p.fft,fp(a),fp(b));std::copy_n(b,p.t,b+p.l);
            auto src=reinterpret_cast<float*>(b);auto dst=reinterpret_cast<float*>(output+size_t(y)*p.nx);
            for(int x=0;x<p.nx;){
                size_t vl=__riscv_vsetvl_e32m2(p.nx-x);
                auto ix=__riscv_vle32_v_u32m2(p.start.data()+x,vl);
                auto rr=__riscv_vfmv_v_f_f32m2(0,vl),ii=__riscv_vfmv_v_f_f32m2(0,vl);
                for(int t=0;t<p.t;t++){
                    auto w=__riscv_vle32_v_f32m2(p.weights.data()+size_t(t)*p.nx+x,vl);
                    rr=__riscv_vfmacc_vv_f32m2(rr,w,__riscv_vluxei32_v_f32m2(src+2*t,ix,vl),vl);
                    ii=__riscv_vfmacc_vv_f32m2(ii,w,__riscv_vluxei32_v_f32m2(src+2*t+1,ix,vl),vl);
                }
                __riscv_vsse32_v_f32m2(dst+2*x,8,rr,vl);__riscv_vsse32_v_f32m2(dst+2*x+1,8,ii,vl);
                x+=int(vl);
            }
        }
    }
}
