// Unwindowed, regularly spaced coherent aperture: remove one complex spectral
// block and add the new one. Use a common phase origin before adding blocks.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <omp.h>
#include <riscv_vector.h>
namespace {
struct F{float r,i;};struct Z{double r,i;};
struct P{
    int n,k,s,b,w,nt,refresh,head=0,count=0;uint64_t seen=0;
    std::vector<int> freq;std::vector<Z> phase,total,ring;
};
int mod(int64_t a,int n){int k=int(a%n);return k<0?k+n:k;}
}
extern "C" void* rr_create(int n,int nk,int ns,int b,int w,int nt,int refresh,const int32_t* freq){
    if(!freq||n<2||n>(1<<24)||nk<1||nk>n||ns<2||b<1||w<2||int64_t(b)*w>n||nt<1||nt>64||refresh<1||uint64_t(nk)*ns*w>(1ull<<27))return nullptr;
    try{
        auto p=std::make_unique<P>();p->n=n;p->k=nk;p->s=ns;p->b=b;p->w=w;p->nt=nt;p->refresh=refresh;
        p->freq.assign(freq,freq+nk);for(auto k:p->freq)if(k<0||k>=n)return nullptr;
        p->phase.resize(n);for(int i=0;i<n;i++){double a=(i>n/2?i-n:i)*(2.*std::acos(-1.)/n);p->phase[i]={std::cos(a),std::sin(a)};}
        p->ring.resize(size_t(nk)*ns*w);p->total.resize(size_t(nk)*ns);return p.release();
    }catch(...){return nullptr;}
}
extern "C" void rr_free(void* h){delete static_cast<P*>(h);}
extern "C" uint64_t rr_bytes(void* h){auto& p=*static_cast<P*>(h);return (p.ring.size()+p.phase.size()+p.total.size())*sizeof(Z)+p.freq.size()*sizeof(int);}
extern "C" int rr_echo_finite(const float* x,size_t count){
    for(size_t j=0;j<count;){
        size_t n=__riscv_vsetvl_e32m4(count-j);auto v=__riscv_vreinterpret_v_f32m4_u32m4(__riscv_vle32_v_f32m4(x+j,n));
        auto a=__riscv_vand_vx_u32m4(v,0x7fffffffU,n);if(__riscv_vfirst_m_b8(__riscv_vmsgeu_vx_u32m4_b8(a,0x7f800000U,n),n)>=0)return 0;
        j+=n;
    }
    return 1;
}
extern "C" void rr_reset(void* h){
    auto& p=*static_cast<P*>(h);p.seen=0;p.count=p.head=0;std::fill(p.total.begin(),p.total.end(),Z{0,0});
}
extern "C" int rr_push(void* h,const F* block,F* selected){
    auto& p=*static_cast<P*>(h);int n=p.n,b=p.b,w=p.w;
    int t=int(p.seen%uint64_t(n))*int64_t(b)%n;
    int center=mod(int64_t(t)-(w-1)*int64_t(b)+(w*b)/2-b/2,n);
    bool ready=p.count+1>=w,replace=p.count==w,rebase=ready&&((p.seen+1)%p.refresh==0);
    size_t stride=size_t(p.k)*p.s;auto* slot=p.ring.data()+p.head*stride;
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int k=0;k<p.k;k++){
        auto a=p.phase[mod(-int64_t(p.freq[k])*t,n)];auto q=p.phase[mod(int64_t(p.freq[k])*center,n)];
        for(int j=0;j<p.s;j++){
            size_t c=size_t(k)*p.s+j;F z=block[c];Z add{a.r*z.r-a.i*z.i,a.r*z.i+a.i*z.r};
            auto& tot=p.total[c];if(replace){tot.r-=slot[c].r;tot.i-=slot[c].i;}
            slot[c]=add;
            if(rebase){tot={0,0};for(int r=0;r<w;r++){auto x=p.ring[r*stride+c];tot.r+=x.r;tot.i+=x.i;}}
            else{tot.r+=add.r;tot.i+=add.i;}
            if(ready)selected[c]={float(q.r*tot.r-q.i*tot.i),float(q.r*tot.i+q.i*tot.r)};
        }
    }
    p.seen++;p.count=std::min(w,p.count+1);p.head=(p.head+1)%w;return ready;
}
