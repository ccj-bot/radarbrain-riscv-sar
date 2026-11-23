// Gray-first derivative of the NX normalize -> myorder -> gamma formula.
// Histograms and maxima are data-dependent; only inverse-transfer tables may be reused.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <limits>
#include <type_traits>
#include <vector>
#include <omp.h>
#include <riscv_vector.h>
#include "nx_energy_view.hpp"
namespace {
struct F{float r,i;};struct D{double r,i;};
constexpr int B=4096;
struct Thresholds{std::array<double,255> cut;std::array<uint8_t,B> entry;};
// Top 17 positive-double bits: six mantissa bits per exponent. This also resolves
// the dark tail for small gamma. A lookup proposes a bin; comparisons with the
// actual thresholds and a literal fallback near ties determine the final answer.
struct PowerTable{std::array<double,255> cut;std::array<uint8_t,65536> seed;};
struct P{
    int h,w,nt;bool adaptive,flip;double gamma;
    std::vector<double> magnitude;
    std::array<std::unique_ptr<Thresholds>,256> cache;
    std::array<std::unique_ptr<PowerTable>,256> gamma2;std::unique_ptr<PowerTable> hist2;
    bool certify=false,predict=false;int last_bin=0;uint64_t attempts=0,proved=0,fallbacks=0,current_proposals=0,current_proofs=0;std::vector<int> cuts;
    uint64_t coarse_attempts=0,coarse_proofs=0,uniform_histogram_points=0;
};
template<class Z>double mag(Z z){
    double a=std::hypot(double(z.r),double(z.i));return std::isfinite(a)?a:0.;
}
double exponent(int bin,const P& p){return p.gamma*(p.adaptive?std::log(.2)/std::log(double(bin)/256.):1.);}
uint8_t legacy_level(double v,double exp){
    double z=std::abs(exp-1.)>1e-12?std::pow(v,exp):v;
    return uint8_t(std::round(std::clamp(z,0.,1.)*255.));
}
Thresholds& lut(P& p,int bin,double e){
    if(p.cache[bin])return *p.cache[bin];
    auto tab=std::make_unique<Thresholds>();
    for(int k=0;k<255;k++)tab->cut[k]=std::pow((k+.5)/255.,1./e);
    int g=0;for(int j=0;j<B;j++){double low=double(j)/B;while(g<255 && low>=tab->cut[g])++g;tab->entry[j]=uint8_t(g);}
    p.cache[bin]=std::move(tab);return *p.cache[bin];
}
template<class Z>
void run(P& p,const Z* z,uint8_t* out,int mode,double* info){
    const bool cached=mode>0,fast=mode>1;
    const int n=p.w*p.h;double peak=0.;
    if(cached&&p.magnitude.size()!=size_t(n))p.magnitude.resize(n);
    #pragma omp parallel for num_threads(p.nt) reduction(max:peak) schedule(static)
    for(int i=0;i<n;i++){
        double v;
        if(!fast)v=mag(z[i]);
        else{
            double a=double(z[i].r),b=double(z[i].i);
            if constexpr(sizeof(Z)==sizeof(F)){
                v=std::sqrt(a*a+b*b);
            }else{
                double m=std::max(std::abs(a),std::abs(b));
                v=(m>1.e149||(m!=0.&&m<1.e-149))?std::hypot(a,b):std::sqrt(a*a+b*b);
            }
            if(!std::isfinite(v))v=0.;
        }
        if(cached)p.magnitude[i]=v;peak=std::max(peak,v);
    }
    if(fast&&peak>0.){
        // Exact hypot for near-tied global maxima so the normalization reference
        // is the same as the literal NX calculation.
        double exact=0.,bound=peak*(1.-1e-14);
        #pragma omp parallel for num_threads(p.nt) reduction(max:exact) schedule(static)
        for(int i=0;i<n;i++)if(p.magnitude[i]>=bound)exact=std::max(exact,mag(z[i]));
        peak=exact;
    }
    if(peak<=1e-12){std::fill_n(out,n,0);info[0]=peak;info[1]=0;info[2]=1;return;}
    int best=1;
    if(p.adaptive){
        std::vector<std::array<uint64_t,256>> counts(p.nt); // sums are reset every frame
        #pragma omp parallel num_threads(p.nt)
        {
            auto& h=counts[omp_get_thread_num()];h.fill(0);
            #pragma omp for schedule(static)
            for(int i=0;i<n;i++){
                double v=(cached?p.magnitude[i]:mag(z[i]))/peak;
                if(fast&&v>0.&&std::abs(v*255.-std::nearbyint(v*255.))<1e-12)v=mag(z[i])/peak;
                if(cached)p.magnitude[i]=v;
                h[std::min(255,int(v*255.))]++;
            }
        }
        std::array<uint64_t,256> sum{};for(auto& local:counts)for(int k=0;k<256;k++)sum[k]+=local[k];
        for(int k=2;k<256;k++)if(sum[k]>sum[best])best=k;
    }
    double e=exponent(best,p);const Thresholds* th=cached&&std::abs(e-1.)>1e-12?&lut(p,best,e):nullptr;
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int group=0;group<(n-1)/512+1;group++){
        int end=std::min<int64_t>(n,(int64_t(group)+1)*512);
        for(int pos=group*512;pos<end;){
          int row=pos/p.w,base=row*p.w,stop=std::min(p.w,end-base);
          uint8_t* dst=out+(p.flip?p.h-1-row:row)*size_t(p.w);
          for(int j=pos-base;j<stop;j++){
            double v=cached?(p.adaptive?p.magnitude[base+j]:p.magnitude[base+j]/peak):mag(z[base+j])/peak;
            if(!th){
                if(fast&&v>0.&&std::abs((v*255.-.5)-std::nearbyint(v*255.-.5))<1e-12)v=mag(z[base+j])/peak;
                dst[j]=legacy_level(v,e);continue;
            }
            if(v==0.){dst[j]=0;continue;}
            int k=th->entry[std::min(B-1,int(v*B))];
            while(k<255&&v>=th->cut[k])++k;
            // Resolve the double rounding of inverse thresholds at a quantizer boundary.
            if((k<255&&std::abs(v-th->cut[k])<=1e-13*std::max(v,1e-300))||
               (k>0&&std::abs(v-th->cut[k-1])<=1e-13*std::max(v,1e-300)))dst[j]=legacy_level(fast?mag(z[base+j])/peak:v,e);
            else dst[j]=uint8_t(k);
          }
          pos=base+stop;
        }
    }
    info[0]=peak;info[1]=p.adaptive?best:0;info[2]=e;
}
inline int power_key(double x){
    uint64_t bits;std::memcpy(&bits,&x,sizeof(bits));return int(std::min<uint64_t>(65535,bits>>46));
}
std::unique_ptr<PowerTable> make_power(double e,bool hist){
    auto t=std::make_unique<PowerTable>();
    for(int i=0;i<255;i++){
        double v=hist?(i+1)/255.:(i+.5)/255.;t->cut[i]=hist?v*v:std::pow(v,2./e);
    }
    int k=0;for(int j=0;j<65536;j++){
        double v;uint64_t bits=uint64_t(j)<<46;std::memcpy(&v,&bits,sizeof(v));
        while(k<255&&v>=t->cut[k])++k;t->seed[j]=uint8_t(k);
    }
    return t;
}
inline int power_bin(const PowerTable& t,double v){
    int k=t.seed[power_key(v)];while(k<255&&v>=t.cut[k])++k;return k;
}
inline bool near(const PowerTable& t,int k,double v){
    double err=2e-13*std::max(v,1.e-300);
    return (k>0&&std::abs(v-t.cut[k-1])<=err)||(k<255&&std::abs(v-t.cut[k])<=err);
}
// Previous histogram only proposes a partition. The fresh frame must prove
// that every competing bin is bounded by the candidate, including first-bin tie handling.
void propose(P& p,const std::array<uint64_t,256>& h,int best){
    p.last_bin=best;p.cuts={1};uint64_t cap=std::max<uint64_t>(1,h[best]*4/5);
    auto add=[&](int x){if(p.cuts.back()!=x)p.cuts.push_back(x);};
    auto segment=[&](int begin,int end){
        uint64_t sum=0;for(int i=begin;i<end;i++){if(sum && sum+h[i]>cap){add(i);sum=0;}sum+=h[i];}add(end);
    };
    segment(1,best);add(best+1);segment(best+1,256);
}
template<class E> bool prove(P& p,const E* powers,int n,double peak,const NxEnergyView* energy=nullptr){
    if(!p.last_bin||p.cuts.size()<2||p.cuts.size()>16)return false;
    using Counts=std::array<int64_t,16>;struct Pair{Counts lo{},hi{};};
    const int count=int(p.cuts.size());double lower[16],upper[16];
    for(int j=0;j<count-1;j++){
        double x=peak*(p.cuts[j]/255.);x*=x;
        // Covers normalization/division, hypot and square rounding for the finite normal range.
        // Values within this interval are allowed on either side; ties are never guessed.
        if constexpr(std::is_same_v<E,float>){
            // Widen for converting an already rounded binary64 power to binary32
            // and for casting the comparison threshold used by the vector.
            lower[j]=std::nextafter(float(x*(1.-2.e-7)-1e-44),-std::numeric_limits<float>::infinity());
            upper[j]=std::nextafter(float(x*(1.+2.e-7)+1e-44),std::numeric_limits<float>::infinity());
        }else{lower[j]=x*(1.-2.e-13);upper[j]=x*(1.+2.e-13);}
    }
    auto dominates=[&](Pair total){
        total.lo[count-1]=total.hi[count-1]=n;
        int id=int(std::lower_bound(p.cuts.begin(),p.cuts.end(),p.last_bin)-p.cuts.begin());
        int64_t at_least=total.lo[id+1]-total.hi[id];if(at_least<1)return false;
        for(int j=0;j<count-1;j++)if(j!=id){auto limit=total.hi[j+1]-total.lo[j];if(limit>at_least||(j<id&&limit==at_least))return false;}
        return true;
    };
    std::vector<Pair> locals(p.nt);
    if(energy&&energy->ensure_cell){
        p.coarse_attempts++;
        #pragma omp parallel num_threads(p.nt)
        {
            auto& q=locals[omp_get_thread_num()];
            #pragma omp for schedule(static)
            for(int k=0;k<energy->nspan;k++){auto s=energy->spans[k];int sz=int(s.end-s.begin);
                for(int j=0;j<count-1;j++){if(s.hi<lower[j])q.lo[j]+=sz;if(s.lo<upper[j])q.hi[j]+=sz;}
            }
        }
        Pair envelope;for(auto& q:locals){for(int j=0;j<count-1;j++){envelope.lo[j]+=q.lo[j];envelope.hi[j]+=q.hi[j];}q=Pair{};}
        if(dominates(envelope)){p.coarse_proofs++;return true;}
    }
    #pragma omp parallel num_threads(p.nt)
    {
        auto& loc=locals[omp_get_thread_num()];
        if(energy){
            // Entire cells often fall on one side of a bound. Cell extrema
            // were measured while interpolating this frame, not predicted.
            #pragma omp for schedule(static)
            for(int k=0;k<energy->nspan;k++){
                auto sp=energy->spans[k];int64_t sz=sp.end-sp.begin;
                for(int j=0;j<count-1;j++){
                    if(energy->ensure_cell&&sp.hi>=lower[j]&&sp.lo<upper[j]){
                        energy->ensure_cell(energy->owner,k);sp=energy->spans[k];
                    }
                    if(sp.hi<lower[j]){loc.lo[j]+=sz;loc.hi[j]+=sz;continue;}
                    if(sp.lo>=upper[j])continue;
                    bool l=sp.lo<lower[j],u=sp.hi>=upper[j];
                    if(!u)loc.hi[j]+=sz;
                    for(uint32_t i=sp.begin;(l||u)&&i<sp.end;){
                        size_t vl;
                        if constexpr(std::is_same_v<E,float>){
                            vl=__riscv_vsetvl_e32m4(sp.end-i);auto a=__riscv_vle32_v_f32m4(powers+i,vl);
                            if(l)loc.lo[j]+=__riscv_vcpop_m_b8(__riscv_vmflt_vf_f32m4_b8(a,float(lower[j]),vl),vl);
                            if(u)loc.hi[j]+=__riscv_vcpop_m_b8(__riscv_vmflt_vf_f32m4_b8(a,float(upper[j]),vl),vl);
                        }else{
                            vl=__riscv_vsetvl_e64m4(sp.end-i);auto a=__riscv_vle64_v_f64m4(powers+i,vl);
                            if(l)loc.lo[j]+=__riscv_vcpop_m_b16(__riscv_vmflt_vf_f64m4_b16(a,lower[j],vl),vl);
                            if(u)loc.hi[j]+=__riscv_vcpop_m_b16(__riscv_vmflt_vf_f64m4_b16(a,upper[j],vl),vl);
                        }
                        i+=uint32_t(vl);
                    }
                }
            }
        }else if constexpr(std::is_same_v<E,double>){
          #pragma omp for schedule(static)
          for(int tile=0;tile<(n-1)/1024+1;tile++){
            int last=std::min<int64_t>(n,(int64_t(tile)+1)*1024);
            for(int i=tile*1024;i<last;){
                size_t vl=__riscv_vsetvl_e64m4(last-i);auto a=__riscv_vle64_v_f64m4(powers+i,vl);
                for(int j=0;j<count-1;j++){
                    loc.lo[j]+=__riscv_vcpop_m_b16(__riscv_vmflt_vf_f64m4_b16(a,lower[j],vl),vl);
                    loc.hi[j]+=__riscv_vcpop_m_b16(__riscv_vmflt_vf_f64m4_b16(a,upper[j],vl),vl);
                }
                i+=int(vl);
            }
          }
        }
    }
    Pair total;for(auto& q:locals)for(int j=0;j<count-1;j++){total.lo[j]+=q.lo[j];total.hi[j]+=q.hi[j];}
    return dominates(total);
}
template<class E,class Exact,class Zero> void render_power(P& p,uint8_t* out,double* info,const int32_t* selected,int count,
                                        const E* raw,double top,Exact exact,Zero zero,const NxEnergyView* energy){
    const int n=p.h*p.w;double peak=0.;
    if(top>0.){
      if(energy){
        const double bound=top*(1.-(std::is_same_v<E,float>?2e-7:1e-14))-(std::is_same_v<E,float>?1e-44:0.);
        #pragma omp parallel for num_threads(p.nt) schedule(static) reduction(max:peak)
        for(int k=0;k<energy->nspan;k++){auto sp=energy->spans[k];if(sp.hi>=bound){
            if(energy->ensure_cell)energy->ensure_cell(energy->owner,k);
            for(uint32_t i=sp.begin;i<sp.end;i++)if(raw[i]>=bound)peak=std::max(peak,exact(i));}}
      }else{
        #pragma omp parallel for num_threads(p.nt) schedule(static) reduction(max:peak)
        for(int i=0;i<n;i++)if(raw[i]>=top*(1.-1e-14))peak=std::max(peak,exact(i));
      }
    }
    if(peak<=1e-12){std::fill_n(out,selected?count:n,0);info[0]=peak;info[1]=0;info[2]=1;return;}
    const double inv=1./peak;int best=1;bool normalized=false,certified=false;
    auto maybe=[&](const PowerTable& t,int k,double v){
        if constexpr(std::is_same_v<E,float>){
            double gap=std::abs(v)*2e-7+(1e-44*inv)*inv+2e-313;
            return (k>0&&std::abs(v-t.cut[k-1])<=gap)||(k<255&&std::abs(v-t.cut[k])<=gap);
        }else return near(t,k,v);
    };
    if(p.adaptive&&p.certify&&p.last_bin){p.attempts++;certified=prove(p,raw,n,peak,energy);if(certified){p.proved++;best=p.last_bin;}}
    if(p.adaptive&&!certified&&p.predict&&n>=32768){
        if(energy&&energy->ensure_samples)energy->ensure_samples(energy->owner,nullptr,0);
        // A fresh, stratified sample proposes competitors; it never authorizes
        // the gamma. The complete current population must still prove the winner.
        std::array<uint64_t,256> counts{};int step=(n+8191)/8192;uint32_t rnd=0x9e3779b9u;
        for(int j=0;j<n;j+=step){
            rnd=rnd*1664525u+1013904223u;int at=j+int((uint64_t(rnd)*std::min(step,n-j))>>32);
            double v=std::sqrt(double(raw[at]))*inv;counts[std::clamp(int(std::min(1.,v)*255.),0,255)]++;
        }
        int candidate=1;for(int i=2;i<256;i++)if(counts[i]>counts[candidate])candidate=i;
        auto old=p.cuts;int old_bin=p.last_bin;propose(p,counts,candidate);
        if(old_bin!=candidate||old!=p.cuts){
            p.current_proposals++;certified=prove(p,raw,n,peak,energy);
            if(certified){best=candidate;p.current_proofs++;}
        }
    }
    if(p.adaptive&&!certified){
        if(p.certify)p.fallbacks++;
        if(!p.hist2)p.hist2=make_power(1,true);
        std::vector<std::array<uint64_t,256>> cnt(p.nt);
        uint64_t uniform=0;
        #pragma omp parallel num_threads(p.nt) reduction(+:uniform)
        {
            auto& a=cnt[omp_get_thread_num()];a.fill(0);
            auto count_at=[&](int i){
                double v=std::min(1.,(raw[i]*inv)*inv);if(!energy)p.magnitude[i]=v;
                int k=power_bin(*p.hist2,v);
                if(maybe(*p.hist2,k,v)&&(v>0.||std::is_same_v<E,float>))k=std::min(255,int(exact(i)/peak*255.));
                a[k]++;
            };
            if(energy&&energy->ensure_cell){
                #pragma omp for schedule(guided,16)
                for(int k=0;k<energy->nspan;k++){
                    auto s=energy->spans[k];double lo=std::min(1.,(s.lo*inv)*inv),hi=std::min(1.,(s.hi*inv)*inv);
                    int low=power_bin(*p.hist2,lo),high=power_bin(*p.hist2,hi);
                    if(low==high&&!maybe(*p.hist2,low,lo)&&!maybe(*p.hist2,high,hi)){a[low]+=s.end-s.begin;uniform+=s.end-s.begin;continue;}
                    energy->ensure_cell(energy->owner,k);for(uint32_t i=s.begin;i<s.end;i++)count_at(i);
                }
            }else{
                #pragma omp for schedule(static)
                for(int i=0;i<n;i++)count_at(i);
            }
        }
        p.uniform_histogram_points+=uniform;
        std::array<uint64_t,256> sum{};for(auto& a:cnt)for(int k=0;k<256;k++)sum[k]+=a[k];
        for(int k=2;k<256;k++)if(sum[k]>sum[best])best=k;
        normalized=!energy;if(p.certify)propose(p,sum,best);
    }
    double e=exponent(best,p);if(!p.gamma2[best])p.gamma2[best]=make_power(std::abs(e-1.)<=1e-12?1.:e,false);
    const auto& t=*p.gamma2[best];
    auto shade=[&](int i)->uint8_t{
        double v=normalized?p.magnitude[i]:std::min(1.,(raw[i]*inv)*inv);
        if(v<1.e-300){
            if constexpr(std::is_same_v<E,float>){if(v==0.&&t.cut[0]>(1e-44*inv)*inv+2e-313)return 0;}
            return v==0.&&zero(i)?0:legacy_level(exact(i)/peak,e);
        }
        int k=power_bin(t,v);return maybe(t,k,v)?legacy_level(exact(i)/peak,e):uint8_t(k);
    };
    if(selected){
        if(energy&&energy->ensure_samples)energy->ensure_samples(energy->owner,selected,count);
        #pragma omp parallel for num_threads(p.nt) schedule(static)
        for(int j=0;j<count;j++)out[j]=shade(selected[j]);
        info[0]=peak;info[1]=p.adaptive?best:0;info[2]=e;return;
    }
    if(energy&&energy->ensure_samples)energy->ensure_samples(energy->owner,nullptr,0);
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int group=0;group<(n-1)/512+1;group++){
        int end=std::min<int64_t>(n,(int64_t(group)+1)*512);
        for(int pos=group*512;pos<end;){
            int row=pos/p.w,base=row*p.w,stop=std::min(p.w,end-base);auto dst=out+size_t(p.flip?p.h-1-row:row)*p.w;
            for(int j=pos-base;j<stop;j++){
                dst[j]=shade(base+j);
            }
            pos=base+stop;
        }
    }
    info[0]=peak;info[1]=p.adaptive?best:0;info[2]=e;
}
template<class Z> void power_run(P& p,const Z* z,uint8_t* out,double* info,const int32_t* selected=nullptr,int count=0,
                                 const double* supplied=nullptr,double supplied_max=0.){
    int n=p.h*p.w;double top=0.;int extreme=0;
    if(p.magnitude.size()!=size_t(n))p.magnitude.resize(n);
    if(supplied){top=supplied_max;extreme=!(top>=0.&&std::isfinite(top));}
    else{
        #pragma omp parallel for num_threads(p.nt) schedule(static) reduction(max:top) reduction(|:extreme)
        for(int i=0;i<n;i++){
            double r=z[i].r,b=z[i].i,v=0.;
            if(std::isfinite(r)&&std::isfinite(b)){
                double m=std::max(std::abs(r),std::abs(b));
                if(m>1.e142||(m>0.&&m<1.e-142))extreme=1;else v=r*r+b*b;
            }
            p.magnitude[i]=v;top=std::max(top,v);
        }
    }
    if(extreme){
        if(!selected)run(p,z,out,2,info);
        else{std::vector<uint8_t> tmp(n);run(p,z,tmp.data(),2,info);for(int i=0;i<count;i++)out[i]=tmp[selected[i]];}
        return;
    }
    auto exact=[&](int i){return mag(z[i]);};
    auto zero=[&](int i){return z[i].r==0.&&z[i].i==0.;};
    render_power(p,out,info,selected,count,supplied?supplied:p.magnitude.data(),top,exact,zero,nullptr);
}
}
extern "C" void* gray_create(int h,int w,int nt,int adaptive,double gamma,int flip){
    if(h<1||w<1||int64_t(h)*w>INT32_MAX||nt<1||!(gamma>=.05&&gamma<=8)||!std::isfinite(gamma))return nullptr;
    try{auto p=std::make_unique<P>();p->h=h;p->w=w;p->nt=nt;p->adaptive=adaptive;p->gamma=gamma;p->flip=flip;return p.release();}catch(...){return nullptr;}
}
extern "C" void gray_free(void* h){delete static_cast<P*>(h);}
extern "C" int gray_apply(void* h,const void* input,uint8_t* out,int wide,int optimized,double* info){
    try{auto& p=*static_cast<P*>(h);if(wide)run(p,static_cast<const D*>(input),out,optimized,info);
        else run(p,static_cast<const F*>(input),out,optimized,info);return 0;}catch(...){return -1;}
}
extern "C" int gray_power(void* h,const void* input,uint8_t* out,int wide,double* info){
    try{auto& p=*static_cast<P*>(h);if(wide)power_run(p,static_cast<const D*>(input),out,info);
        else power_run(p,static_cast<const F*>(input),out,info);return 0;}catch(...){return -1;}
}
extern "C" int gray_power_selected(void* h,const void* input,uint8_t* out,int wide,const int32_t* selected,int count,double* info){
    auto& p=*static_cast<P*>(h);if(!selected||count<0||p.h!=1||count>p.w)return -1;
    try{if(wide)power_run(p,static_cast<const D*>(input),out,info,selected,count);
        else power_run(p,static_cast<const F*>(input),out,info,selected,count);return 0;}catch(...){return -1;}
}
extern "C" int gray_cached_selected(void* h,const D* input,const double* power,double maximum,uint8_t* out,const int32_t* selected,int count,double* info){
    auto& p=*static_cast<P*>(h);if(!power||!selected||p.h!=1||count<0||count>p.w)return -1;
    try{power_run(p,input,out,info,selected,count,power,maximum);return 0;}catch(...){return -1;}
}
extern "C" void gray_set_certification(void* h,int enabled){auto& p=*static_cast<P*>(h);p.certify=bool(enabled);p.last_bin=0;p.cuts.clear();}
extern "C" void gray_set_prediction(void* h,int enabled){auto& p=*static_cast<P*>(h);p.predict=p.certify&&enabled;}
extern "C" void gray_predict_stats(const void* h,uint64_t* info){const auto& p=*static_cast<const P*>(h);info[0]=p.current_proposals;info[1]=p.current_proofs;}
extern "C" void gray_deferred_stats(const void* h,uint64_t* info){const auto& p=*static_cast<const P*>(h);info[0]=p.coarse_attempts;info[1]=p.coarse_proofs;info[2]=p.magnitude.size()*sizeof(double);info[3]=p.uniform_histogram_points;}
extern "C" int gray_energy(void* h,const NxEnergyView* f,uint8_t* out,const int32_t* selected,int count,double* info){
    if(!h||!f||f->abi!=NxEnergyView::version||!f->ready||!out||!info)return -1;
    auto& p=*static_cast<P*>(h);if(p.h!=1||p.w!=f->size||count<0||count>p.w)return -1;
    try{
        if(!(f->top>=0.&&std::isfinite(f->top))||(f->powers32&&f->top>0.&&(f->top<1e-36||f->top>1e36))){
            std::vector<D> full(f->size);f->copy_complex(f->owner,reinterpret_cast<double*>(full.data()));
            if(!selected)run(p,full.data(),out,2,info);
            else{std::vector<uint8_t> tmp(f->size);run(p,full.data(),tmp.data(),2,info);for(int i=0;i<count;i++)out[i]=tmp[selected[i]];}
        }else if(f->powers32){
            auto exact=[&](int i){return f->exact_magnitude(f->owner,i);};auto zero=[](int){return false;};
            render_power(p,out,info,selected,count,f->powers32,f->top,exact,zero,f);
        }else{
            auto exact=[&](int i){return f->exact_magnitude(f->owner,i);};auto zero=[&](int i){return f->powers[i]==0.;};
            render_power(p,out,info,selected,count,f->powers,f->top,exact,zero,f);
        }return 0;
    }catch(...){return -1;}
}
extern "C" void gray_cert_stats(const void* h,uint64_t* info){
    const auto& p=*static_cast<const P*>(h);info[0]=p.attempts;info[1]=p.proved;info[2]=p.fallbacks;info[3]=p.last_bin;info[4]=p.cuts.size();
}
