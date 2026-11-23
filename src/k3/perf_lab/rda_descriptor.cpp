// Native range strip and partial azimuth transform. FFTW plans are shared read-only by workers.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#include <fftw3.h>
#include <omp.h>
namespace {
struct C {float r,i;};
static_assert(sizeof(C)==2*sizeof(float));
inline C cm(C a,C b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
inline C cis(double x,double gain=1.){return {float(gain*std::cos(x)),float(gain*std::sin(x))};}
using Buf=std::unique_ptr<C,decltype(&fftwf_free)>;
Buf buffer(size_t n){return Buf(static_cast<C*>(fftwf_malloc(n*sizeof(C))),fftwf_free);}
fftwf_complex* fp(C* x){return reinterpret_cast<fftwf_complex*>(x);}
struct Worker{Buf a,b; explicit Worker(int n):a(buffer(n)),b(buffer(n)){}};
struct Plan {
    int nm,nr,nfft,naz,start,ns,nk,nt,conv;
    bool chirpz;
    std::vector<C> rp,pre,post,kernel,strip;
    std::vector<int> at;
    std::vector<Worker> workers;
    fftwf_plan range=nullptr,fw=nullptr,bw=nullptr;
    ~Plan(){if(range)fftwf_destroy_plan(range);if(fw)fftwf_destroy_plan(fw);if(bw)fftwf_destroy_plan(bw);}
};
}
extern "C" void *rda_strip_create(int nm,int nr,int nfft,int naz,int start,int ns,const int32_t *indices,int nk,int nt){
    if(nm<1||nm>naz||nr<1||nr>nfft||ns<2||start<0||start>nfft-ns||nk<1||nk>naz||nt<1||
       naz>(1<<24)||nfft>(1<<24))return nullptr;
    const double pi=std::acos(-1.);
    try{
        auto p=std::make_unique<Plan>();p->nm=nm;p->nr=nr;p->nfft=nfft;p->naz=naz;p->start=start;p->ns=ns;p->nk=nk;p->nt=nt;
        p->at.resize(nk);int lo=naz,hi=-naz;
        for(int i=0;i<nk;i++){
            if(indices[i]<0||indices[i]>=naz)return nullptr;
            int k=indices[i]>naz/2?indices[i]-naz:indices[i];
            p->at[i]=k;lo=std::min(lo,k);hi=std::max(hi,k);
        }
        int n=1;while(n<nm+hi-lo)n*=2;p->chirpz=n<naz;p->conv=p->chirpz?n:naz;
        p->strip.resize(size_t(nm)*ns);p->rp.resize(ns);
        for(int i=0;i<ns;i++)p->rp[i]=cis(-pi*(nr-1.)*(start+i)/nfft,1./nr);
        for(int j=0;j<nt;j++){
            p->workers.emplace_back(std::max(nfft,p->conv));auto& w=p->workers.back();if(!w.a||!w.b)return nullptr;
        }
        // The release FFTW bridge may have selected four worker threads. Each new
        // 1-D plan here is single-threaded; rows are scheduled by the outer OpenMP loop.
        if(!fftwf_init_threads())return nullptr;
        int old_threads=fftwf_planner_nthreads();fftwf_plan_with_nthreads(1);
        auto& w=p->workers[0];
        p->range=fftwf_plan_dft_1d(nfft,fp(w.a.get()),fp(w.b.get()),FFTW_BACKWARD,FFTW_ESTIMATE);
        p->fw=fftwf_plan_dft_1d(p->conv,fp(w.a.get()),fp(w.b.get()),FFTW_FORWARD,FFTW_ESTIMATE);
        if(p->chirpz)p->bw=fftwf_plan_dft_1d(n,fp(w.b.get()),fp(w.a.get()),FFTW_BACKWARD,FFTW_ESTIMATE);
        fftwf_plan_with_nthreads(old_threads);
        if(!p->range||!p->fw||(p->chirpz&&!p->bw))return nullptr;
        p->post.resize(nk);
        if(p->chirpz){
            p->pre.resize(nm);p->kernel.resize(n);
            for(int j=0;j<nm;j++)p->pre[j]=cis((-pi/naz)*j*(double(j)+2.*lo));
            std::fill_n(w.a.get(),n,C{0,0});
            for(int d=1-nm;d<=hi-lo;d++)w.a.get()[(d+n)%n]=cis((pi/naz)*d*double(d));
            fftwf_execute_dft(p->fw,fp(w.a.get()),fp(w.b.get()));std::copy_n(w.b.get(),n,p->kernel.data());
            for(int i=0;i<nk;i++){int k=p->at[i],j=k-lo;p->at[i]=j;p->post[i]=cis((pi/naz)*(2.*(nm/2)*k-double(j)*j),1./n);}
        }else{
            for(int i=0;i<nk;i++){int k=p->at[i];p->at[i]=indices[i];p->post[i]=cis((2.*pi/naz)*(nm/2)*k);}
        }
        return p.release();
    }catch(...){return nullptr;}
}
extern "C" void rda_strip_free(void* handle){delete static_cast<Plan*>(handle);}
extern "C" int rda_conv(const void* handle){return static_cast<const Plan*>(handle)->conv;}
extern "C" uint64_t rda_work_bytes(const void* handle){
    const auto& p=*static_cast<const Plan*>(handle);
    return sizeof(C)*(p.rp.size()+p.pre.size()+p.post.size()+p.kernel.size()+p.strip.size()+2ull*p.nt*std::max(p.nfft,p.conv))+sizeof(int)*p.at.size();
}
extern "C" void rda_strip_forward(void* handle,const C* echo,C* selected){
    auto& p=*static_cast<Plan*>(handle);
    #pragma omp parallel num_threads(p.nt)
    {
        auto& w=p.workers[omp_get_thread_num()];C *a=w.a.get(),*b=w.b.get();
        #pragma omp for
        for(int m=0;m<p.nm;m++){
            std::memcpy(a,echo+size_t(m)*p.nr,sizeof(C)*p.nr);
            std::fill(a+p.nr,a+p.nfft,C{0,0});
            fftwf_execute_dft(p.range,fp(a),fp(b));
            for(int j=0;j<p.ns;j++)p.strip[size_t(m)*p.ns+j]=cm(b[p.start+j],p.rp[j]);
        }
        #pragma omp for
        for(int j=0;j<p.ns;j++){
            if(p.chirpz){
                for(int m=0;m<p.nm;m++)a[m]=cm(p.strip[size_t(m)*p.ns+j],p.pre[m]);
                std::fill(a+p.nm,a+p.conv,C{0,0});fftwf_execute_dft(p.fw,fp(a),fp(b));
                for(int k=0;k<p.conv;k++)b[k]=cm(b[k],p.kernel[k]);
                fftwf_execute_dft(p.bw,fp(b),fp(a));
                for(int k=0;k<p.nk;k++)selected[size_t(k)*p.ns+j]=cm(a[p.at[k]],p.post[k]);
            }else{
                for(int m=0;m<p.nm;m++)a[m]=p.strip[size_t(m)*p.ns+j];
                std::fill(a+p.nm,a+p.conv,C{0,0});fftwf_execute_dft(p.fw,fp(a),fp(b));
                for(int k=0;k<p.nk;k++)selected[size_t(k)*p.ns+j]=cm(b[p.at[k]],p.post[k]);
            }
        }
    }
}
extern "C" void rda_lut_correct(const C* input,const int32_t* j,const C* left,const C* right,C* out,int n,int nt){
    #pragma omp parallel for schedule(static) num_threads(nt)
    for(int i=0;i<n;i++){
        C a=cm(left[i],input[j[i]]),b=cm(right[i],input[j[i]+1]);out[i]={a.r+b.r,a.i+b.i};
    }
}
