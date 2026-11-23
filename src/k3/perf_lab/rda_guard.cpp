// Identify where finite-precision inverse differences could cross a discrete
// display boundary. The caller must supply a magnitude error budget per row.
// A screened empirical budget is not a proof for an arbitrary FFT/BLAS build.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <limits>
#include <vector>
#include <omp.h>
#ifdef __riscv_vector
#include <riscv_vector.h>
#endif
namespace {
struct Z{float r,i;};
struct P{int h,w,nt,mode=0;double peak=0.,exp=1.;std::vector<double> mag,err;std::vector<int> cuts;bool optimize=false;uint64_t proofs=0,full=0;};
inline int hist(double x){return std::clamp(int(x*255.),0,255);}
inline uint8_t gray(double m,double peak,double e){
    double v=m/peak;if(std::abs(e-1.)>1e-12)v=std::pow(v,e);
    return uint8_t(std::round(std::clamp(v,0.,1.)*255.));
}
void partition(P& p,const std::array<int64_t,256>& counts,int best){
    p.cuts={1};auto add=[&](int k){if(p.cuts.back()!=k)p.cuts.push_back(k);};
    auto region=[&](int a,int b){int64_t sum=0,cap=std::max<int64_t>(1,counts[best]*4/5);
        for(int k=a;k<b;k++){if(sum>0&&sum+counts[k]>cap){add(k);sum=0;}sum+=counts[k];}add(b);};
    region(1,best);add(best+1);region(best+1,256);
}
bool same_mode(P& p,double peak){
    if(p.cuts.size()<2||p.cuts.size()>12||p.mode<1)return false;
    struct Count{std::array<int64_t,12> lo{},hi{};};std::vector<Count> counts(p.nt);
    int n=int(p.cuts.size());double eps=peak*3e-13+1e-300;
    #pragma omp parallel num_threads(p.nt)
    {
        auto& c=counts[omp_get_thread_num()];
        #pragma omp for schedule(static)
        for(int y=0;y<p.h;y++){
            const double* row=p.mag.data()+size_t(y)*p.w;double err=p.err[y]+eps;
            for(int j=0;j<n-1;j++){
                double mid=peak*(p.cuts[j]/255.),lo=mid-err,hi=mid+err;
#ifdef __riscv_vector
                for(int x=0;x<p.w;){size_t vl=__riscv_vsetvl_e64m4(p.w-x);auto m=__riscv_vle64_v_f64m4(row+x,vl);
                    c.lo[j]+=__riscv_vcpop_m_b16(__riscv_vmflt_vf_f64m4_b16(m,lo,vl),vl);
                    c.hi[j]+=__riscv_vcpop_m_b16(__riscv_vmflt_vf_f64m4_b16(m,hi,vl),vl);x+=int(vl);}
#else
                for(int x=0;x<p.w;x++){c.lo[j]+=row[x]<lo;c.hi[j]+=row[x]<hi;}
#endif
            }
        }
    }
    Count c;for(auto& s:counts)for(int j=0;j<n-1;j++){c.lo[j]+=s.lo[j];c.hi[j]+=s.hi[j];}
    c.lo[n-1]=c.hi[n-1]=p.h*p.w;int j=int(std::lower_bound(p.cuts.begin(),p.cuts.end(),p.mode)-p.cuts.begin());
    int64_t minc=c.lo[j+1]-c.hi[j];if(minc<=0)return false;
    for(int i=0;i<n-1;i++)if(i!=j){int64_t maxc=c.hi[i+1]-c.lo[i];if(maxc>minc||(maxc==minc&&i<j))return false;}
    return true;
}
}
extern "C" void* rg_create(int h,int w,int nt){
    if(h<1||w<1||int64_t(h)*w>INT32_MAX||nt<1||nt>64)return nullptr;
    try{auto p=std::make_unique<P>();p->h=h;p->w=w;p->nt=nt;p->mag.resize(size_t(h)*w);p->err.resize(h);return p.release();}catch(...){return nullptr;}
}
extern "C" void rg_free(void* h){delete static_cast<P*>(h);}
extern "C" void rg_optimize(void* h,int on){auto& p=*static_cast<P*>(h);p.optimize=on!=0;}
extern "C" void rg_mode_counts(const void* h,uint64_t* x){auto& p=*static_cast<const P*>(h);x[0]=p.proofs;x[1]=p.full;}
extern "C" int rg_peak(void* h,const Z* z,const double* errors,uint8_t* mask){
    auto& p=*static_cast<P*>(h);double lower=0.;int bad=0;
    #pragma omp parallel for num_threads(p.nt) reduction(max:lower) reduction(|:bad) schedule(static)
    for(int y=0;y<p.h;y++){
        double d=errors[y];if(!(d>=0.)||!std::isfinite(d))bad=1;p.err[y]=d;
        double top=0.;int x=0;
#ifdef __riscv_vector
        if(p.optimize){
            auto vmax=__riscv_vfmv_v_f_f64m1(0.,1);
            for(;x<p.w;){size_t vl=__riscv_vsetvl_e32m2(p.w-x);size_t at=size_t(y)*p.w+x;
                auto pair=__riscv_vlseg2e32_v_f32m2x2(reinterpret_cast<const float*>(z+at),vl);
                auto ar=__riscv_vfwcvt_f_f_v_f64m4(__riscv_vget_v_f32m2x2_f32m2(pair,0),vl),ai=__riscv_vfwcvt_f_f_v_f64m4(__riscv_vget_v_f32m2x2_f32m2(pair,1),vl);
                auto m=__riscv_vfsqrt_v_f64m4(__riscv_vfmacc_vv_f64m4(__riscv_vfmul_vv_f64m4(ar,ar,vl),ai,ai,vl),vl);
                auto broken=__riscv_vmor_mm_b16(__riscv_vmfne_vv_f64m4_b16(m,m,vl),__riscv_vmfgt_vf_f64m4_b16(m,std::numeric_limits<double>::max(),vl),vl);
                if(__riscv_vfirst_m_b16(broken,vl)>=0)bad=1;
                __riscv_vse64_v_f64m4(p.mag.data()+at,m,vl);vmax=__riscv_vfredmax_vs_f64m4_f64m1(m,vmax,vl);x+=int(vl);
            }
            top=__riscv_vfmv_f_s_f64m1_f64(vmax);
        }
#endif
        for(;x<p.w;x++){
            size_t i=size_t(y)*p.w+x;double a=z[i].r,b=z[i].i,v=std::sqrt(a*a+b*b);if(!std::isfinite(v))bad=1;
            p.mag[i]=v;top=std::max(top,v);
        }
        lower=std::max(lower,top-d);
    }
    if(bad)return -1;
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int y=0;y<p.h;y++)for(int x=0;x<p.w;x++){size_t i=size_t(y)*p.w+x;mask[i]=p.mag[i]+p.err[y]>=lower*(1.-1e-14);}
    return 0;
}
extern "C" int rg_levels(void* h,double peak,uint8_t* out,uint8_t* mask,double* info){
    auto& p=*static_cast<P*>(h);if(!(peak>1e-12)||!std::isfinite(peak))return -1;
    p.peak=peak;int best=p.mode;const double inv=1./peak;
    if(p.optimize&&same_mode(p,peak))p.proofs++;
    else{
    p.full++;struct Counts{std::array<int,256> sure{};std::array<int,257> diff{};};std::vector<Counts> local(p.nt);
    #pragma omp parallel num_threads(p.nt)
    {
        auto& c=local[omp_get_thread_num()];
        #pragma omp for schedule(static)
        for(int y=0;y<p.h;y++){double d=p.err[y]/peak+2e-13;
            for(int x=0;x<p.w;x++){double v=p.mag[size_t(y)*p.w+x]/peak;
                int a=hist(std::max(0.,v-d)),b=hist(std::min(1.,v+d));
                if(a==b)c.sure[a]++;c.diff[a]++;c.diff[b+1]--;
            }
        }
    }
    std::array<int64_t,256> sure{},upper{};for(auto& a:local)for(int i=0;i<256;i++){sure[i]+=a.sure[i];upper[i]+=a.diff[i];}
    for(int i=1;i<256;i++)upper[i]+=upper[i-1];
    best=1;for(int i=2;i<256;i++)if(sure[i]>sure[best])best=i;
    for(int i=1;i<256;i++)if(i!=best && (upper[i]>sure[best]||(i<best&&upper[i]==sure[best])))return 1;
    if(p.optimize)partition(p,upper,best);
    }
    p.mode=best;p.exp=std::log(.2)/std::log(double(best)/256.);info[0]=best;info[1]=p.exp;
    std::array<double,255> cut;std::array<uint8_t,4096> lut;
    for(int i=0;i<255;i++)cut[i]=std::pow((i+.5)/255.,1./p.exp);
    int k=0;for(int i=0;i<4096;i++){double v=i/4096.;while(k<255&&v>=cut[k])k++;lut[i]=uint8_t(k);}
    std::array<double,257> levels;levels[0]=-std::numeric_limits<double>::infinity();for(int i=0;i<255;i++)levels[i+1]=cut[i];levels[256]=std::numeric_limits<double>::infinity();
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int y=0;y<p.h;y++){
        double d=p.err[y]/peak+2e-13;
        int x=0;
#ifdef __riscv_vector
        if(p.optimize)for(;x<p.w;){
            size_t vl=__riscv_vsetvl_e64m4(p.w-x);size_t offset=size_t(y)*p.w+x;auto m=__riscv_vle64_v_f64m4(p.mag.data()+offset,vl);
            auto v=__riscv_vfmin_vf_f64m4(__riscv_vfmul_vf_f64m4(m,inv,vl),1.,vl);
            auto ix=__riscv_vminu_vx_u32m2(__riscv_vfncvt_rtz_xu_f_w_u32m2(__riscv_vfmul_vf_f64m4(v,4096.,vl),vl),4095,vl);
            auto level=__riscv_vzext_vf4_u32m2(__riscv_vluxei32_v_u8mf2(lut.data(),ix,vl),vl);
            auto index=__riscv_vsll_vx_u32m2(level,3,vl);
            auto high=__riscv_vluxei32_v_f64m4(levels.data()+1,index,vl);auto inc=__riscv_vmfge_vv_f64m4_b16(v,high,vl);
            while(__riscv_vfirst_m_b16(inc,vl)>=0){
                level=__riscv_vmerge_vvm_u32m2(level,__riscv_vadd_vx_u32m2(level,1,vl),inc,vl);index=__riscv_vsll_vx_u32m2(level,3,vl);
                high=__riscv_vluxei32_v_f64m4(levels.data()+1,index,vl);inc=__riscv_vmfge_vv_f64m4_b16(v,high,vl);
            }
            auto low=__riscv_vluxei32_v_f64m4(levels.data(),index,vl);
            auto flag=__riscv_vmor_mm_b16(__riscv_vmfle_vv_f64m4_b16(__riscv_vfsub_vf_f64m4(v,d,vl),low,vl),__riscv_vmfge_vv_f64m4_b16(__riscv_vfadd_vf_f64m4(v,d,vl),high,vl),vl);
            auto mask8=__riscv_vmerge_vxm_u8mf2(__riscv_vmv_v_x_u8mf2(0,vl),1,flag,vl);
            __riscv_vse8_v_u8mf2(mask+offset,mask8,vl);
            __riscv_vse8_v_u8mf2(out+size_t(p.h-1-y)*p.w+x,__riscv_vnsrl_wx_u8mf2(__riscv_vnsrl_wx_u16m1(level,0,vl),0,vl),vl);x+=int(vl);
        }
#endif
        for(;x<p.w;x++){
            int i=y*p.w+x;double v=std::min(1.,p.mag[i]/peak);
            int k=lut[std::min(4095,int(v*4096.))];while(k<255&&v>=cut[k])++k;
            mask[i]=(k>0&&v-d<=cut[k-1])||(k<255&&v+d>=cut[k]);
            out[(p.h-1-y)*p.w+x]=uint8_t(k);
        }
    }
    return 0;
}
extern "C" void rg_patch(void* h,const int32_t* ids,const Z* z,int n,uint8_t* out){
    auto& p=*static_cast<P*>(h);
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int j=0;j<n;j++){
        int i=ids[j],y=i/p.w,x=i%p.w;
        out[(p.h-1-y)*p.w+x]=gray(std::hypot(double(z[j].r),double(z[j].i)),p.peak,p.exp);
    }
}
// Sparse inverse projection at named coordinates only. A and transposed B
// are contiguous frequency vectors. This arithmetic can differ at the last bits
// from a platform BLAS; measure it against the actual reference, not just theory.
extern "C" void rg_project(void* h,const Z* A,const Z* BT,int nk,const int32_t* ids,int count,int kind,Z* out){
    auto& p=*static_cast<P*>(h);
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int j=0;j<count;j++){
        int id=ids[j];const Z* a=A+size_t(id%p.w)*nk;const Z* b=BT+size_t(id/p.w)*nk;
        if(kind==0){
            double r=0.,i=0.;for(int k=0;k<nk;k++){r+=double(a[k].r)*b[k].r-double(a[k].i)*b[k].i;i+=double(a[k].r)*b[k].i+double(a[k].i)*b[k].r;}
            out[j]={float(r),float(i)};
        }else if(kind<3){
            float r=0.,i=0.;for(int k=0;k<nk;k++){
                if(kind==1){
                    // Fold one rounded complex product per input frequency.
                    r+=std::fma(a[k].r,b[k].r,-(a[k].i*b[k].i));i+=std::fma(a[k].i,b[k].r,a[k].r*b[k].i);
                }else{
                    r=std::fma(-a[k].i,b[k].i,std::fma(a[k].r,b[k].r,r));i=std::fma(a[k].i,b[k].r,std::fma(a[k].r,b[k].i,i));
                }
            }
            out[j]={r,i};
        }else{
            // Evaluate conventional complex products in the reduction order of
            // one supported OpenBLAS kernel. Query/calibrate on the installed
            // library before using this for its last-bit decisions.
            unsigned opt=unsigned(kind-3);bool swap=opt&1,aligned=opt&2,vec=opt&4;
            float r=0.,i=0.;
            for(int start=0;start<nk;){
                int size=nk-start;if(size>=256)size=128;else if(size>128)size=aligned?((size/2+7)/8)*8:(size+1)/2;
                float pr=0.,pi=0.;int k=start;
#ifdef __riscv_vector
                if(vec){
                    auto vr=__riscv_vfmv_v_f_f32m1(0.f,1),vi=__riscv_vfmv_v_f_f32m1(0.f,1);
                    for(;k<start+size;){
                        size_t vl=__riscv_vsetvl_e32m2(start+size-k);
                        auto aa=__riscv_vlseg2e32_v_f32m2x2(reinterpret_cast<const float*>(a+k),vl);
                        auto bb=__riscv_vlseg2e32_v_f32m2x2(reinterpret_cast<const float*>(b+k),vl);
                        auto ar=__riscv_vget_v_f32m2x2_f32m2(aa,0),ai=__riscv_vget_v_f32m2x2_f32m2(aa,1);
                        auto br=__riscv_vget_v_f32m2x2_f32m2(bb,0),bi=__riscv_vget_v_f32m2x2_f32m2(bb,1);
                        auto re=__riscv_vfmsac_vv_f32m2(__riscv_vfmul_vv_f32m2(ai,bi,vl),ar,br,vl);
                        auto im=swap?__riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(ai,br,vl),ar,bi,vl):
                                     __riscv_vfmacc_vv_f32m2(__riscv_vfmul_vv_f32m2(ar,bi,vl),ai,br,vl);
                        vr=__riscv_vfredosum_vs_f32m2_f32m1(re,vr,vl);vi=__riscv_vfredosum_vs_f32m2_f32m1(im,vi,vl);k+=int(vl);
                    }
                    pr=__riscv_vfmv_f_s_f32m1_f32(vr);pi=__riscv_vfmv_f_s_f32m1_f32(vi);
                }
#endif
                for(;k<start+size;k++){
                    pr+=std::fma(a[k].r,b[k].r,-(a[k].i*b[k].i));
                    pi+=swap?std::fma(a[k].r,b[k].i,a[k].i*b[k].r):std::fma(a[k].i,b[k].r,a[k].r*b[k].i);
                }
                r+=pr;i+=pi;start+=size;
            }
            out[j]={r,i};
        }
    }
}
