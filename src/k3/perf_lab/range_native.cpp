// Cached complex128 FFTW plans for the same range-strip IFFT/CZT as range_strip.py.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>
#include <fftw3.h>
#include <omp.h>
namespace {
struct Z{double r,i;};struct F{float r,i;};
inline Z prod(Z a,Z b){return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};}
using Buf=std::unique_ptr<Z,decltype(&fftw_free)>;
Buf makebuf(size_t n){return Buf(static_cast<Z*>(fftw_malloc(sizeof(Z)*n)),fftw_free);}
fftw_complex* fp(Z* a){return reinterpret_cast<fftw_complex*>(a);}
struct Scratch{Buf a,b;explicit Scratch(int n):a(makebuf(n)),b(makebuf(n)){}};
struct P {
    int nr,nfft,cnt,first,n,nt;bool czt;
    std::vector<Z> pre,kernel,post;std::vector<Scratch> w;
    fftw_plan f=nullptr,b=nullptr;
    ~P(){if(f)fftw_destroy_plan(f);if(b)fftw_destroy_plan(b);}
};
template<class Input>
void execute(P& p,const Input* echo,int m,float* re,float* im){
    #pragma omp parallel num_threads(p.nt)
    {
        auto& s=p.w[omp_get_thread_num()];Z* a=s.a.get();Z* b=s.b.get();
        #pragma omp for schedule(static)
        for(int j=0;j<m;j++){
            const Input* in=echo+size_t(j)*p.nr;
            if(p.czt){for(int i=0;i<p.nr;i++)a[i]=prod(Z{double(in[i].r),double(in[i].i)},p.pre[i]);}
            else{for(int i=0;i<p.nr;i++)a[i]={double(in[i].r),double(in[i].i)};}
            std::fill(a+p.nr,a+p.n,Z{0,0});
            Z* vals;
            if(p.czt){
                fftw_execute_dft(p.f,fp(a),fp(b));
                for(int i=0;i<p.n;i++)b[i]=prod(b[i],p.kernel[i]);
                fftw_execute_dft(p.b,fp(b),fp(a));vals=a;
            }else{
                fftw_execute_dft(p.b,fp(a),fp(b));vals=b+p.first;
            }
            float *rr=re+size_t(j)*p.cnt,*ii=im+size_t(j)*p.cnt;
            for(int i=0;i<p.cnt;i++){Z v=prod(vals[i],p.post[i]);rr[i]=float(v.r);ii[i]=float(v.i);}
        }
    }
}
}
extern "C" void* range_plan_create(int nr,int nf,int first,int cnt,int n,int threads,int czt,
                                   const Z* pre,const Z* kernel,const Z* post){
    if(nr<1||nr>nf||first<0||cnt<2||cnt>nf||first>nf-cnt||threads<1||n<nr||n<cnt||
       (!czt&&n!=nf)||!post||(czt&&(!pre||!kernel)))return nullptr;
    try{
        auto p=std::make_unique<P>();p->nr=nr;p->nfft=nf;p->first=first;p->cnt=cnt;p->n=n;p->nt=threads;p->czt=czt;
        if(czt){p->pre.assign(pre,pre+nr);p->kernel.assign(kernel,kernel+n);}
        p->post.assign(post,post+cnt);if(czt)for(auto& v:p->post){v.r/=n;v.i/=n;}
        for(int j=0;j<threads;j++){p->w.emplace_back(n);auto& w=p->w.back();if(!w.a||!w.b)return nullptr;}
        if(!fftw_init_threads())return nullptr;
        int old=fftw_planner_nthreads();fftw_plan_with_nthreads(1);
        Z* a=p->w[0].a.get();Z* b=p->w[0].b.get();
        if(czt)p->f=fftw_plan_dft_1d(n,fp(a),fp(b),FFTW_FORWARD,FFTW_ESTIMATE);
        p->b=fftw_plan_dft_1d(n,czt?fp(b):fp(a),czt?fp(a):fp(b),FFTW_BACKWARD,FFTW_ESTIMATE);
        fftw_plan_with_nthreads(old);
        if(!p->b||(czt&&!p->f))return nullptr;
        return p.release();
    }catch(...){return nullptr;}
}
extern "C" void range_plan_free(void* p){delete static_cast<P*>(p);}
extern "C" void range_execute_f64(void* p,const Z* input,int m,float* re,float* im){execute(*static_cast<P*>(p),input,m,re,im);}
extern "C" void range_execute_f32(void* p,const F* input,int m,float* re,float* im){execute(*static_cast<P*>(p),input,m,re,im);}
