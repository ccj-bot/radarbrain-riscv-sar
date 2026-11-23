// NX single-lane complex range / azimuth FFT from already available 4I+4Q words.
// The original 100 zero time samples, half-length range circshift, and 20+20
// discarded range cells are fixed in this profile. No acquisition or driver code.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <fftw3.h>
#include <omp.h>
namespace {
struct Z{double r,i;};using Buf=std::unique_ptr<Z,decltype(&fftw_free)>;
struct S{Buf a,b;S(size_t n):a(static_cast<Z*>(fftw_malloc(n*sizeof(Z))),fftw_free),b(static_cast<Z*>(fftw_malloc(n*sizeof(Z))),fftw_free){}};
fftw_complex* fp(Z* z){return reinterpret_cast<fftw_complex*>(z);}
struct P{int na,nr,nt,tile=0;std::vector<S> work,strips;fftw_plan range=nullptr,az=nullptr,az_many=nullptr;
    ~P(){if(range)fftw_destroy_plan(range);if(az)fftw_destroy_plan(az);if(az_many)fftw_destroy_plan(az_many);}
};
}
extern "C" void* nx_front_create(int na,int nr,int nt){
    if(na<4||na%2||na>32768||nr<128||nr%2||nr>32768||nt<1||nt>64)return nullptr;
    try{auto p=std::make_unique<P>();p->na=na;p->nr=nr;p->nt=nt;
        for(int i=0;i<nt;i++){p->work.emplace_back(std::max(na,nr));if(!p->work.back().a||!p->work.back().b)return nullptr;}
        if(!fftw_init_threads())return nullptr;auto& w=p->work[0];int old=fftw_planner_nthreads();fftw_plan_with_nthreads(1);
        p->range=fftw_plan_dft_1d(nr,fp(w.a.get()),fp(w.b.get()),FFTW_FORWARD,FFTW_ESTIMATE);
        p->az=fftw_plan_dft_1d(na,fp(w.a.get()),fp(w.b.get()),FFTW_FORWARD,FFTW_ESTIMATE);fftw_plan_with_nthreads(old);
        return p->range&&p->az?p.release():nullptr;
    }catch(...){return nullptr;}
}
extern "C" void nx_front_free(void* h){delete static_cast<P*>(h);}
extern "C" void nx_range(void* h,const int16_t* words,int chirps,int lane,Z* rows){
    auto& p=*static_cast<P*>(h);
    #pragma omp parallel num_threads(p.nt)
    {
        auto& w=p.work[omp_get_thread_num()];auto a=w.a.get(),b=w.b.get();
        #pragma omp for schedule(static)
        for(int m=0;m<chirps;m++){
            const int16_t* v=words+size_t(m)*p.nr*8+lane;auto z=rows+size_t(m)*p.nr;
            std::fill_n(a,100,Z{0,0});
            for(int j=100;j<p.nr;j++)a[j]={double(v[j*8]),double(v[j*8+4])};
            fftw_execute_dft(p.range,fp(a),fp(b));
            std::fill_n(z,20,Z{0,0});std::fill_n(z+p.nr-20,20,Z{0,0});
            for(int j=20;j<p.nr-20;j+=2){z[j]=b[j];z[j+1]={-b[j+1].r,-b[j+1].i};}
        }
    }
}
extern "C" void nx_azimuth(void* h,const Z* ring,int first,Z* spec){
    auto& p=*static_cast<P*>(h);
    #pragma omp parallel num_threads(p.nt)
    {
        auto& w=p.work[omp_get_thread_num()];auto a=w.a.get(),b=w.b.get();
        #pragma omp for schedule(static)
        for(int j=0;j<p.nr;j++){
            if(j<20||j>=p.nr-20){for(int k=0;k<p.na;k++)spec[size_t(k)*p.nr+j]={0,0};continue;}
            int m=0;for(int r=first;r<p.na;r++)a[m++]=ring[size_t(r)*p.nr+j];
            for(int r=0;r<first;r++)a[m++]=ring[size_t(r)*p.nr+j];
            fftw_execute_dft(p.az,fp(a),fp(b));
            for(int k=0;k<p.na;k++){int q=k+p.na/2;if(q>=p.na)q-=p.na;
                spec[size_t(q)*p.nr+j]=(k&1)?Z{-b[k].r,-b[k].i}:b[k];}
        }
    }
}
// Reuse one small chirp-major buffer per X100 worker: each copy reads neighboring
// range cells of the original ring. FFTW transforms all independent columns of
// this strip in one call, with identical sample indices and frequency shifts.
extern "C" int nx_front_strip_plan(void* h,int tile){
    if(!h||(tile!=4&&tile!=8&&tile!=16&&tile!=32&&tile!=64))return -1;
    auto& p=*static_cast<P*>(h);if(p.tile)return p.tile==tile?0:-1;
    try{
        std::vector<S> work;for(int j=0;j<p.nt;j++){work.emplace_back(size_t(p.na)*tile);if(!work.back().a||!work.back().b)return -1;}
        int old=fftw_planner_nthreads();fftw_plan_with_nthreads(1);
        p.az_many=fftw_plan_many_dft(1,&p.na,tile,fp(work[0].a.get()),nullptr,tile,1,fp(work[0].b.get()),nullptr,tile,1,FFTW_FORWARD,FFTW_ESTIMATE);
        fftw_plan_with_nthreads(old);if(!p.az_many)return -1;
        p.strips.swap(work);p.tile=tile;return 0;
    }catch(...){return -1;}
}
extern "C" void nx_azimuth_strip(void* h,const Z* ring,int first,Z* spec){
    auto& p=*static_cast<P*>(h);int T=p.tile,na=p.na,nr=p.nr;
    #pragma omp parallel num_threads(p.nt)
    {
        auto& scratch=p.strips[omp_get_thread_num()];auto a=scratch.a.get(),b=scratch.b.get();
        #pragma omp for schedule(static)
        for(int m=0;m<na;m++){auto z=spec+size_t(m)*nr;std::fill_n(z,20,Z{0,0});std::fill_n(z+nr-20,20,Z{0,0});}
        #pragma omp for schedule(static)
        for(int j=20;j<nr-20;j+=T){
            int lanes=std::min(T,nr-20-j);
            for(int m=0;m<na;m++){
                int row=first+m;if(row>=na)row-=na;Z* dst=a+size_t(m)*T;
                std::memcpy(dst,ring+size_t(row)*nr+j,lanes*sizeof(Z));if(lanes!=T)std::fill(dst+lanes,dst+T,Z{0,0});
            }
            fftw_execute_dft(p.az_many,fp(a),fp(b));
            for(int k=0;k<na;k++){
                int q=k+na/2;if(q>=na)q-=na;const Z* src=b+size_t(k)*T;Z* dst=spec+size_t(q)*nr+j;
                if(k&1)for(int c=0;c<lanes;c++)dst[c]={-src[c].r,-src[c].i};
                else std::memcpy(dst,src,lanes*sizeof(Z));
            }
        }
    }
}
