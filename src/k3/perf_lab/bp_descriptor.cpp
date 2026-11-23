// Fixed-geometry sphere BP. Range samples stay live; only their addresses/weights are planned.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include <riscv_vector.h>
#include <omp.h>
namespace {
constexpr int T=64;
struct Plan {
    int np,nm,nr,nt,mode,bits=0,sub=0;
    int nx=0,ny=0,stride=0;
    float dphase=0;
    std::vector<uint32_t> code;
    std::vector<int32_t> offsets;
    std::vector<float> frac,cs,sn;
    std::vector<float> source4;
};
using V=vfloat32m2_t;
using W=vfloat64m4_t;
inline V load(const float* p,size_t n){return __riscv_vle32_v_f32m2(p,n);}
inline V mul(V x,V y,size_t n){return __riscv_vfmul_vv_f32m2(x,y,n);}
inline V times(V x,float y,size_t n){return __riscv_vfmul_vf_f32m2(x,y,n);}
inline V add(V x,V y,size_t n){return __riscv_vfadd_vv_f32m2(x,y,n);}
inline V sub(V x,V y,size_t n){return __riscv_vfsub_vv_f32m2(x,y,n);}
inline V plus(V x,float y,size_t n){return __riscv_vfadd_vf_f32m2(x,y,n);}
inline V madd(V x,V y,V z,size_t n){return __riscv_vfmacc_vv_f32m2(z,x,y,n);}
inline V go(const float* p,vuint32m2_t ix,size_t n){return __riscv_vluxei32_v_f32m2(p,ix,n);}
inline V fl(vuint32m2_t ix,size_t n){return __riscv_vfcvt_f_xu_v_f32m2(ix,n);}

template<bool packed,bool bank=false>
void apply(const Plan& h,const float* hr,const float* hi,double* re,double* im,int first_m,int nm){
    const int b=h.bits,low=b-h.sub;
    const auto mask=packed?(uint32_t(1)<<b)-1:0u;
    const auto lomask=packed?(uint32_t(1)<<low)-1:0u;
    const float unit=std::ldexp(1.f,-b),half=std::ldexp(.5f,-h.sub);
    const int across=bank?(h.nx+T-1)/T:0;
    const int tile_count=bank?h.ny*across:(h.np+T-1)/T;
    #pragma omp parallel for schedule(static) num_threads(h.nt)
    for(int tile=0;tile<tile_count;tile++){
        int row=0,col=0,start=tile*T,count=std::min(T,h.np-start);
        if constexpr(bank){row=tile/across;col=tile%across*T;start=row*h.nx+col;count=std::min(T,h.nx-col);}
        double sr[T]={},si[T]={};
        for(int m=0;m<nm;m++){
            size_t k=(size_t(tile)*h.nm+first_m+m)*T;
            if constexpr(bank)k=size_t(row)*h.stride+h.offsets[first_m+m]+col;
            const float* pr=hr+size_t(m)*h.nr;const float* pi=hi+size_t(m)*h.nr;
            for(int j=0;j<count;){
                size_t vl=__riscv_vsetvl_e32m2(count-j),pos=k+j;
                auto d=__riscv_vle32_v_u32m2(h.code.data()+pos,vl);
                V co,sn,t;vuint32m2_t off;
                if constexpr(packed){
                    auto bad=__riscv_vmseq_vx_u32m2_b16(d,UINT32_MAX,vl);
                    d=__riscv_vmerge_vxm_u32m2(d,0,bad,vl);
                    off=__riscv_vsll_vx_u32m2(__riscv_vsrl_vx_u32m2(d,b,vl),2,vl);
                    t=times(fl(__riscv_vand_vx_u32m2(d,mask,vl),vl),unit,vl);
                    auto phase_index=__riscv_vsll_vx_u32m2(__riscv_vsrl_vx_u32m2(d,low,vl),2,vl);
                    V c0=go(h.cs.data(),phase_index,vl),s0=go(h.sn.data(),phase_index,vl);
                    V residual=times(plus(times(fl(__riscv_vand_vx_u32m2(d,lomask,vl),vl),unit,vl),-half,vl),h.dphase,vl);
                    V z=mul(residual,residual,vl);
                    // The phase table spacing guarantees |residual| <= 0.18 radians.
                    V ss=mul(residual,plus(mul(plus(times(z,1.f/120,vl),-1.f/6,vl),z,vl),1.f,vl),vl);
                    V cc=plus(mul(plus(mul(plus(times(z,-1.f/720,vl),1.f/24,vl),z,vl),-.5f,vl),z,vl),1.f,vl);
                    co=sub(mul(c0,cc,vl),mul(s0,ss,vl),vl);
                    sn=add(mul(s0,cc,vl),mul(c0,ss,vl),vl);
                    co=__riscv_vfmerge_vfm_f32m2(co,0.f,bad,vl);
                    sn=__riscv_vfmerge_vfm_f32m2(sn,0.f,bad,vl);
                }else{
                    off=d;t=load(h.frac.data()+pos,vl);co=load(h.cs.data()+pos,vl);sn=load(h.sn.data()+pos,vl);
                }
                V vr0=go(pr,off,vl),vi0=go(pi,off,vl);
                V vr=madd(t,sub(go(pr+1,off,vl),vr0,vl),vr0,vl);
                V vi=madd(t,sub(go(pi+1,off,vl),vi0,vl),vi0,vl);
                V xr=sub(mul(vr,co,vl),mul(vi,sn,vl),vl),xi=add(mul(vi,co,vl),mul(vr,sn,vl),vl);
                W rr=__riscv_vle64_v_f64m4(sr+j,vl),ii=__riscv_vle64_v_f64m4(si+j,vl);
                __riscv_vse64_v_f64m4(sr+j,__riscv_vfwadd_wv_f64m4(rr,xr,vl),vl);
                __riscv_vse64_v_f64m4(si+j,__riscv_vfwadd_wv_f64m4(ii,xi,vl),vl);
                j+=int(vl);
            }
        }
        for(int j=0;j<count;j++){re[start+j]=sr[j]/nm;im[start+j]=si[j]/nm;}
    }
}
// Fixed-lattice path: keep both complex accumulators in vector registers across all
// pulses instead of writing two arrays to L1 on every pulse. Accumulation order is unchanged.
void bank_registers(Plan& h,const float* hr,const float* hi,double* re,double* im,int first_m,int nm,bool interleaved){
    int across=(h.nx+T-1)/T;
    if(interleaved){
        h.source4.resize(size_t(nm)*h.nr*4);
        #pragma omp parallel for num_threads(h.nt) schedule(static)
        for(int m=0;m<nm;m++){
            size_t start=size_t(m)*h.nr;auto p=h.source4.data()+start*4;
            for(int j=0;j<h.nr;j++){
                int q=std::min(j+1,h.nr-1);p[4*j]=hr[start+j];p[4*j+1]=hi[start+j];
                p[4*j+2]=hr[start+q]-hr[start+j];p[4*j+3]=hi[start+q]-hi[start+j];
            }
        }
    }
    #pragma omp parallel for num_threads(h.nt) schedule(static)
    for(int tile=0;tile<h.ny*across;tile++){
        int row=tile/across,col=tile%across*T,stop=std::min(h.nx,col+T);
        for(int x=col;x<stop;){
            size_t vl=__riscv_vsetvl_e32m2(stop-x);W rr=__riscv_vfmv_v_f_f64m4(0.,vl),ii=__riscv_vfmv_v_f_f64m4(0.,vl);
            for(int m=0;m<nm;m++){
                size_t k=size_t(row)*h.stride+h.offsets[first_m+m]+x;auto ix=__riscv_vle32_v_u32m2(h.code.data()+k,vl);
                auto t=load(h.frac.data()+k,vl);V vr,vi;
                if(interleaved){
                    auto row4=h.source4.data()+size_t(m)*h.nr*4;auto offset=__riscv_vsll_vx_u32m2(ix,2,vl);
                    auto v=__riscv_vluxseg4ei32_v_f32m2x4(row4,offset,vl);
                    vr=madd(t,__riscv_vget_v_f32m2x4_f32m2(v,2),__riscv_vget_v_f32m2x4_f32m2(v,0),vl);
                    vi=madd(t,__riscv_vget_v_f32m2x4_f32m2(v,3),__riscv_vget_v_f32m2x4_f32m2(v,1),vl);
                }else{
                    const float* a=hr+size_t(m)*h.nr,*b=hi+size_t(m)*h.nr;
                    auto v0=go(a,ix,vl),v1=go(b,ix,vl);
                    vr=madd(t,sub(go(a+1,ix,vl),v0,vl),v0,vl);vi=madd(t,sub(go(b+1,ix,vl),v1,vl),v1,vl);
                }
                auto co=load(h.cs.data()+k,vl),sn=load(h.sn.data()+k,vl);
                auto ar=sub(mul(vr,co,vl),mul(vi,sn,vl),vl),ai=add(mul(vi,co,vl),mul(vr,sn,vl),vl);
                rr=__riscv_vfwadd_wv_f64m4(rr,ar,vl);ii=__riscv_vfwadd_wv_f64m4(ii,ai,vl);
            }
            auto idx=size_t(row)*h.nx+x;__riscv_vse64_v_f64m4(re+idx,__riscv_vfdiv_vf_f64m4(rr,double(nm),vl),vl);
            __riscv_vse64_v_f64m4(im+idx,__riscv_vfdiv_vf_f64m4(ii,double(nm),vl),vl);x+=int(vl);
        }
    }
}
}
extern "C" void* bp_desc_create(const double* x,const double* y,int np,const double* ap,int nm,int nr,
                                 int first,double dr,double fc,int threads,int mode,uint64_t limit){
    if(np<=0||nm<=0||nr<2||!std::isfinite(dr)||dr<=0||!std::isfinite(fc)||threads<1||nr>0x3fffffff||
       (mode!=0&&mode!=1)||np>INT32_MAX-T||first<0)return nullptr;
    double scale=4.*std::acos(-1.)*fc/3.e8,step=scale*dr;
    size_t padded=(size_t(np)+T-1)/T*T;
    if(!std::isfinite(step)||padded>std::numeric_limits<size_t>::max()/size_t(nm))return nullptr;
    size_t cells=padded*nm;
    try{
        auto h=std::make_unique<Plan>();h->np=np;h->nm=nm;h->nr=nr;h->nt=threads;h->mode=mode;
        uint64_t lut_count=0;
        if(mode){
            int bits=24;
            while(bits>=0 && (uint64_t(nr-1)<<bits)>UINT32_MAX-1)bits--;
            int sub=0;while(sub<20 && std::ldexp(std::abs(step),-sub)>.36)sub++;
            if(bits<sub || std::ldexp(std::abs(step),-sub)>.36)return nullptr;
            lut_count=uint64_t(nr-1)<<sub;if(lut_count>UINT32_MAX/4 || lut_count>limit/8)return nullptr;
            h->bits=bits;h->sub=sub;h->dphase=float(step);
        }
        size_t per=mode?4:16;
        if(cells>(limit-lut_count*8)/per)return nullptr;
        h->code.resize(cells);
        if(mode){
            h->cs.resize(lut_count);h->sn.resize(lut_count);
            for(size_t k=0;k<lut_count;k++){
                double arg=step*(first+std::ldexp(double(k)+.5,-h->sub));
                h->cs[k]=float(std::cos(arg));h->sn[k]=float(std::sin(arg));
            }
        }else{h->cs.resize(cells);h->sn.resize(cells);h->frac.resize(cells);}
        #pragma omp parallel for num_threads(threads) schedule(static)
        for(int tile=0;tile<(np+T-1)/T;tile++){
            int start=tile*T,count=std::min(T,np-start);
            for(int m=0;m<nm;m++)for(int j=0;j<count;j++){
                size_t k=(size_t(tile)*nm+m)*T+j;int p=start+j;
                double dx=x[p]-ap[m],r=std::sqrt(dx*dx+y[p]*y[p]),idx=r/dr-first;
                if(!(idx>=0.&&idx<nr-1.)){h->code[k]=mode?UINT32_MAX:0;continue;}
                if(mode){
                    uint64_t end=uint64_t(nr-1)<<h->bits;
                    h->code[k]=uint32_t(std::min(end-1,uint64_t(std::llround(std::ldexp(idx,h->bits)))));
                }else{
                    int bin=int(idx);h->code[k]=uint32_t(bin)*4;h->frac[k]=float(idx-bin);
                    h->cs[k]=float(std::cos(scale*r));h->sn[k]=float(std::sin(scale*r));
                }
            }
        }
        return h.release();
    }catch(...){return nullptr;}
}
extern "C" uint64_t bp_desc_bytes(const void* p){
    auto& h=*static_cast<const Plan*>(p);
    return (h.code.size()+h.frac.size()+h.cs.size()+h.sn.size())*sizeof(float)+h.offsets.size()*sizeof(int32_t);
}
extern "C" int bp_desc_bits(const void* p){return static_cast<const Plan*>(p)->bits;}
extern "C" void bp_desc_free(void* p){delete static_cast<Plan*>(p);}
extern "C" int bp_desc_block_apply(const void* p,const float* hr,const float* hi,double* re,double* im,int start,int count){
    auto& h=*static_cast<const Plan*>(p);
    if(count<1||start<0||count>h.nm||start>h.nm-count)return -1;
    if(h.mode==2)apply<false,true>(h,hr,hi,re,im,start,count);
    else if(h.mode)apply<true>(h,hr,hi,re,im,start,count);else apply<false>(h,hr,hi,re,im,start,count);
    return 0;
}
extern "C" void bp_desc_apply(const void* p,const float* hr,const float* hi,double* re,double* im){
    bp_desc_block_apply(p,hr,hi,re,im,0,static_cast<const Plan*>(p)->nm);
}
extern "C" int bp_desc_alt(void* p,const float* hr,const float* hi,double* re,double* im,int start,int count,int mode){
    auto& h=*static_cast<Plan*>(p);
    if(h.mode!=2||count<1||start<0||count>h.nm||start>h.nm-count||mode<1||mode>2)return -1;
    try{bank_registers(h,hr,hi,re,im,start,count,mode==2);return 0;}catch(...){return -1;}
}
// Adjacent pixels/pulses can have identical relative displacement on a rectilinear grid.
// Columns for each fractional shift are contiguous. No comparison of echo values is used.
extern "C" void* bp_bank_create(const double* u,int stride,const double* y,int ny,int nx,
                                const int32_t* off,int nm,int nr,int first,double dr,double fc,int nt,uint64_t limit){
    if(!u||!y||!off||stride<nx||ny<1||nx<1||nm<1||nr<2||nr>0x3fffffff||first<0||nt<1||
       !std::isfinite(dr)||dr<=0||!std::isfinite(fc)||int64_t(nx)*ny>INT32_MAX-T)return nullptr;
    size_t cells=size_t(ny)*stride;
    if(size_t(nm)>limit/4 || cells>(limit-size_t(nm)*4)/16)return nullptr;
    for(int m=0;m<nm;m++)if(off[m]<0||off[m]>stride-nx)return nullptr;
    try{
        auto h=std::make_unique<Plan>();h->mode=2;h->np=nx*ny;h->nx=nx;h->ny=ny;h->stride=stride;
        h->nm=nm;h->nt=nt;h->nr=nr;h->offsets.assign(off,off+nm);
        h->code.resize(cells);h->frac.resize(cells);h->cs.resize(cells);h->sn.resize(cells);
        const double scale=4.*std::acos(-1.)*fc/3e8;
        int ambiguous=0;
        #pragma omp parallel for num_threads(nt) schedule(static) reduction(|:ambiguous)
        for(int row=0;row<ny;row++){
            double yy=y[row]*y[row];
            for(int j=0;j<stride;j++){
                double r=std::sqrt(u[j]*u[j]+yy),idx=r/dr-first;size_t k=size_t(row)*stride+j;
                // Rounding two equivalent lattice descriptions must not flip the
                // strict edge predicate. Use the generic plan for such a grid.
                if(std::abs(idx)<1e-8 || std::abs(idx-(nr-1))<1e-8)ambiguous=1;
                if(!(idx>=0 && idx<nr-1))continue;
                int bin=int(idx);h->code[k]=uint32_t(bin)*4;h->frac[k]=float(idx-bin);
                h->cs[k]=float(std::cos(scale*r));h->sn[k]=float(std::sin(scale*r));
            }
        }
        if(ambiguous)return nullptr;
        return h.release();
    }catch(...){return nullptr;}
}
