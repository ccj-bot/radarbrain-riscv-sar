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
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif
namespace {
struct Z{double r,i;};using Buf=std::unique_ptr<Z,decltype(&fftw_free)>;
static_assert(sizeof(Z)==2*sizeof(double));
// Each 64-bit group holds the four signed I lanes or the four Q lanes. A
// contiguous load sees I,Q,I,Q,...; extract the same 16-bit field from each
// group and convert straight to the interleaved complex128 FFTW buffer.
inline void unpack(Z* out,const int16_t* words,int lane,int count){
#if defined(__riscv_vector) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if(reinterpret_cast<uintptr_t>(words)%alignof(int64_t)==0){
        auto src=reinterpret_cast<const int64_t*>(words);
        auto dst=reinterpret_cast<double*>(out);
        size_t left=size_t(2)*count;
        unsigned sh=48-16*lane;
        while(left){
            size_t vl=__riscv_vsetvl_e64m4(left);
            auto x=__riscv_vle64_v_i64m4(src,vl);
            x=__riscv_vsra_vx_i64m4(__riscv_vsll_vx_i64m4(x,sh,vl),48,vl);
            __riscv_vse64_v_f64m4(dst,__riscv_vfcvt_f_x_v_f64m4(x,vl),vl);
            src+=vl;dst+=vl;left-=vl;
        }
        return;
    }
#endif
    for(int j=0;j<count;j++)out[j]={double(words[j*8+lane]),double(words[j*8+lane+4])};
}
inline void strip_copy(Z* dest,const Z* src,size_t n){
#ifdef __riscv_vector
    double* out=reinterpret_cast<double*>(dest);auto in=reinterpret_cast<const double*>(src);
    size_t left=2*n;
    while(left){
        size_t vl=__riscv_vsetvl_e64m8(left);
        __riscv_vse64_v_f64m8(out,__riscv_vle64_v_f64m8(in,vl),vl);
        out+=vl;in+=vl;left-=vl;
    }
#else
    std::memcpy(dest,src,n*sizeof(Z));
#endif
}
inline void copy_range_bins(Z* dest,const Z* src,int count){
#ifdef __riscv_vector
    const double* in=reinterpret_cast<const double*>(src);double* out=reinterpret_cast<double*>(dest);
    size_t left=2*size_t(count);
    // Consecutive 64-bit elements are Re,Im; toggle the sign bit of each odd bin.
    // Use VLMAX for every non-tail iteration (a multiple of four components).
    size_t maxvl=__riscv_vsetvlmax_e64m4();
    auto mask=__riscv_vsll_vx_u64m4(__riscv_vand_vx_u64m4(__riscv_vid_v_u64m4(maxvl),2,maxvl),62,maxvl);
    while(left){
        size_t vl=std::min(left,maxvl);
        auto x=__riscv_vreinterpret_v_f64m4_u64m4(__riscv_vle64_v_f64m4(in,vl));
        __riscv_vse64_v_f64m4(out,__riscv_vreinterpret_v_u64m4_f64m4(__riscv_vxor_vv_u64m4(x,mask,vl)),vl);
        out+=vl;in+=vl;left-=vl;
    }
#else
    for(int k=0;k<count;k+=2){dest[k]=src[k];dest[k+1]={-src[k+1].r,-src[k+1].i};}
#endif
}
struct S{Buf a,b;S(size_t n):a(static_cast<Z*>(fftw_malloc(n*sizeof(Z))),fftw_free),b(static_cast<Z*>(fftw_malloc(n*sizeof(Z))),fftw_free){}};
fftw_complex* fp(Z* z){return reinterpret_cast<fftw_complex*>(z);}
struct P{int na,nr,nt,tile=0;std::vector<S> work,strips;Buf packed{nullptr,fftw_free};fftw_plan range=nullptr,az=nullptr,az_many=nullptr;
    ~P(){if(range)fftw_destroy_plan(range);if(az)fftw_destroy_plan(az);if(az_many)fftw_destroy_plan(az_many);}
};
}
extern "C" void* nx_front_create(int na,int nr,int nt){
    if(na<4||na>32768||nr<128||nr%2||nr>32768||nt<1||nt>64)return nullptr;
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
            const int16_t* v=words+size_t(m)*p.nr*8;auto z=rows+size_t(m)*p.nr;
            std::fill_n(a,100,Z{0,0});unpack(a+100,v+800,lane,p.nr-100);
            fftw_execute_dft(p.range,fp(a),fp(b));copy_range_bins(z+20,b+20,p.nr-40);
            std::fill_n(z,20,Z{0,0});std::fill_n(z+p.nr-20,20,Z{0,0});
        }
    }
}
extern "C" void nx_azimuth(void* h,const Z* ring,int first,Z* spec){
    auto& p=*static_cast<P*>(h);
    if(p.na&1)first=(first+p.na-p.na/2)%p.na; // literal fftshift of the slow-time input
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
                spec[size_t(q)*p.nr+j]=(!(p.na&1)&&(k&1))?Z{-b[k].r,-b[k].i}:b[k];}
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
        std::vector<S> work;for(int j=0;j<p.nt;j++){work.emplace_back(size_t(p.na)*tile);if(!work.back().a||!work.back().b)return -1;
            std::fill_n(work.back().a.get(),size_t(p.na)*tile,Z{0,0});}
        int old=fftw_planner_nthreads();fftw_plan_with_nthreads(1);
        p.az_many=fftw_plan_many_dft(1,&p.na,tile,fp(work[0].a.get()),nullptr,tile,1,fp(work[0].b.get()),nullptr,tile,1,FFTW_FORWARD,FFTW_ESTIMATE);
        fftw_plan_with_nthreads(old);if(!p.az_many)return -1;
        p.strips.swap(work);p.tile=tile;return 0;
    }catch(...){return -1;}
}
extern "C" void nx_azimuth_strip(void* h,const Z* ring,int first,Z* spec){
    auto& p=*static_cast<P*>(h);int T=p.tile,na=p.na,nr=p.nr;
    first=(first+na-na/2)%na;
    #pragma omp parallel num_threads(p.nt)
    {
        auto& scratch=p.strips[omp_get_thread_num()];auto a=scratch.a.get(),b=scratch.b.get();
        #pragma omp for schedule(static) nowait
        for(int m=0;m<na;m++){auto z=spec+size_t(m)*nr;std::fill_n(z,20,Z{0,0});std::fill_n(z+nr-20,20,Z{0,0});}
        #pragma omp for schedule(static)
        for(int j=20;j<nr-20;j+=T){
            int lanes=std::min(T,nr-20-j);
            for(int m=0;m<na;m++){
                int row=first+m;if(row>=na)row-=na;Z* dst=a+size_t(m)*T;
                // Each column is an independent FFT. Unused tail columns keep
                // initialized scratch values; their outputs are never read.
                strip_copy(dst,ring+size_t(row)*nr+j,lanes);
            }
            fftw_execute_dft(p.az_many,fp(a),fp(b));
            for(int k=0;k<na;k++){
                int q=k+na/2;if(q>=na)q-=na;const Z* src=b+size_t(k)*T;Z* dst=spec+size_t(q)*nr+j;
                strip_copy(dst,src,lanes);
            }
        }
    }
}

// Complete physical frame only. Store each range FFT directly in the layout of
// the following plan_many: [range strip][chirp][lane]. No snapshot of the
// row-major range ring is produced. The rolling/inspection API above retains it.
extern "C" int nx_front_pack_plan(void* h){
    if(!h)return -1;
    auto& p=*static_cast<P*>(h);if(!p.tile)return -1;
    if(!p.packed){
        size_t bands=(p.nr-40+p.tile-1)/p.tile;
        p.packed.reset(static_cast<Z*>(fftw_malloc(bands*(size_t(p.na)*p.tile+8)*sizeof(Z))));
    }
    return p.packed?0:-1;
}
extern "C" void nx_front_drop_pack(void* h){static_cast<P*>(h)->packed.reset();}

extern "C" void nx_full_packed(void* h,const int16_t* words,int lane,Z* spec){
    auto& p=*static_cast<P*>(h);int T=p.tile,na=p.na,nr=p.nr,active=nr-40;
    size_t pitch=size_t(na)*T+8;Z* packed=p.packed.get();
    #pragma omp parallel num_threads(p.nt)
    {
        int worker=omp_get_thread_num();auto a=p.work[worker].a.get(),b=p.work[worker].b.get();
        auto slow=p.strips[worker].b.get();
        #pragma omp for schedule(static)
        for(int m=0;m<na;m++){
            const int16_t* v=words+size_t(m)*nr*8;
            // For even nr the two output half-shifts cancel. Shift the input
            // once here, instead of alternating signs in every strip later.
            int half=nr/2;
            std::fill_n(a+half,std::min(100,half),Z{0,0});
            if(half>100)unpack(a+100+half,v+100*8,lane,half-100);
            std::fill_n(a,std::max(0,100-half),Z{0,0});
            int start=std::max(100,half);unpack(a+start-half,v+start*8,lane,nr-start);
            fftw_execute_dft(p.range,fp(a),fp(b));
            int shifted=m+na/2;if(shifted>=na)shifted-=na;
            for(int j=20,i=0;j<nr-20;j+=T,++i){
                Z* dst=packed+i*pitch+size_t(shifted)*T;
                int n=std::min(T,nr-20-j);
                std::memcpy(dst,b+j,n*sizeof(Z));
                if(n!=T)std::fill(dst+n,dst+T,Z{0,0});
            }
            auto row=spec+size_t(m)*nr;
            std::fill_n(row,20,Z{0,0});std::fill_n(row+nr-20,20,Z{0,0});
        }
        #pragma omp for schedule(static)
        for(int i=0;i<(active+T-1)/T;i++){
            int j=20+i*T,n=std::min(T,nr-20-j);
            fftw_execute_dft(p.az_many,fp(packed+size_t(i)*pitch),fp(slow));
            for(int k=0;k<na;k++){
                int q=k+na/2;if(q>=na)q-=na;
                Z* dst=spec+size_t(q)*nr+j;const Z* src=slow+size_t(k)*T;
                std::memcpy(dst,src,n*sizeof(Z));
            }
        }
    }
}
