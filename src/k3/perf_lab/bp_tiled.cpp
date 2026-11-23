// K3 experiment: spherical BP on the same grid as app/bp_k3.cpp.
// Finite geometry, positive dr, double accumulators, float32 range profiles.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <riscv_vector.h>
#include <omp.h>

using V = vfloat64m2_t;
static inline V mul(V a,V b,size_t n){return __riscv_vfmul_vv_f64m2(a,b,n);}
static inline V mul(V a,double b,size_t n){return __riscv_vfmul_vf_f64m2(a,b,n);}
static inline V add(V a,V b,size_t n){return __riscv_vfadd_vv_f64m2(a,b,n);}
static inline V add(V a,double b,size_t n){return __riscv_vfadd_vf_f64m2(a,b,n);}
static inline V sub(V a,V b,size_t n){return __riscv_vfsub_vv_f64m2(a,b,n);}
static inline V splat(double a,size_t n){return __riscv_vfmv_v_f_f64m2(a,n);}
static inline V fma_v(V x,V y,V z,size_t n){return __riscv_vfmacc_vv_f64m2(z,x,y,n);}
static inline V horner(V p,V x,double a,size_t n){return fma_v(p,x,splat(a,n),n);}

// Reduce to [-pi/4, pi/4], retaining the low part of pi/2. The bounded
// phase domain is checked by the caller; the scalar path handles larger phases.
static inline void cis(V a,V& co,V& si,size_t n){
    auto k=__riscv_vfcvt_x_f_v_i64m2(mul(a,0.63661977236758134308,n),n);
    V kd=__riscv_vfcvt_f_x_v_f64m2(k,n);
    V x=__riscv_vfnmsac_vf_f64m2(a,1.57079632673412561417,kd,n);
    x=__riscv_vfnmsac_vf_f64m2(x,6.07710050650619224932e-11,kd,n);
    V z=mul(x,x,n);
    V s=horner(splat(1./6227020800.,n),z,-1./39916800.,n);
    s=horner(s,z,1./362880.,n);s=horner(s,z,-1./5040.,n);
    s=horner(s,z,1./120.,n);s=horner(s,z,-1./6.,n);
    s=fma_v(mul(x,z,n),s,x,n);
    V c=horner(splat(-1./87178291200.,n),z,1./479001600.,n);
    c=horner(c,z,-1./3628800.,n);c=horner(c,z,1./40320.,n);
    c=horner(c,z,-1./720.,n);c=horner(c,z,1./24.,n);
    c=horner(c,z,-.5,n);c=horner(c,z,1.,n);
    auto odd=__riscv_vmsne_vx_i64m2_b32(__riscv_vand_vx_i64m2(k,1,n),0,n);
    V ss=__riscv_vmerge_vvm_f64m2(s,c,odd,n),cc=__riscv_vmerge_vvm_f64m2(c,s,odd,n);
    auto sign_s=__riscv_vsll_vx_i64m2(k,62,n);
    auto sign_c=__riscv_vsll_vx_i64m2(__riscv_vadd_vx_i64m2(k,1,n),62,n);
    si=__riscv_vfsgnjx_vv_f64m2(ss,__riscv_vreinterpret_v_i64m2_f64m2(sign_s),n);
    co=__riscv_vfsgnjx_vv_f64m2(cc,__riscv_vreinterpret_v_i64m2_f64m2(sign_c),n);
}
static inline V gather(const float* base,vuint32m1_t off,size_t n){
    return __riscv_vfwcvt_f_f_v_f64m2(__riscv_vluxei32_v_f32m1(base,off,n),n);
}
extern "C" void bp_strip(const double* x,const double* y,int np,const double* ap,int nm,
    const float* hr,const float* hi,int nr,double dr,double fref,double* re,double* im,int threads,int first){
    constexpr int T=128;
    const double scale=4.*std::acos(-1.)*fref/3.e8;
    double mx=0,my=0,ma=0;
    for(int p=0;p<np;p++){mx=std::max(mx,std::abs(x[p]));my=std::max(my,std::abs(y[p]));}
    for(int m=0;m<nm;m++)ma=std::max(ma,std::abs(ap[m]));
    if(std::abs(scale)*std::hypot(mx+ma,my)>1048576. || nr>1073741823){
        #pragma omp parallel for num_threads(threads)
        for(int p=0;p<np;p++){
            double ar=0,ai=0;
            for(int m=0;m<nm;m++){
                double dx=x[p]-ap[m],r=std::sqrt(dx*dx+y[p]*y[p]),idx=r/dr-first;
                if(!(idx>=0 && idx<nr-1))continue;
                int j=int(idx);double t=idx-j;size_t k=size_t(m)*nr+j;
                double vr=(1-t)*hr[k]+t*hr[k+1],vi=(1-t)*hi[k]+t*hi[k+1];
                double co=std::cos(scale*r),sn=std::sin(scale*r);ar+=vr*co-vi*sn;ai+=vr*sn+vi*co;
            }
            re[p]=ar/nm;im[p]=ai/nm;
        }
        return;
    }
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int base=0;base<np;base+=T){
        const int count=std::min(T,np-base);
        double yy[T],sr[T]={},si[T]={};
        for(int p=0;p<count;p++)yy[p]=y[base+p]*y[base+p];
        for(int m=0;m<nm;m++){
            auto pr=hr+size_t(m)*nr,pi=hi+size_t(m)*nr;
            for(int p=0;p<count;){
                size_t n=__riscv_vsetvl_e64m2(count-p);
                V dx=add(__riscv_vle64_v_f64m2(x+base+p,n),-ap[m],n);
                V r=__riscv_vfsqrt_v_f64m2(add(mul(dx,dx,n),__riscv_vle64_v_f64m2(yy+p,n),n),n);
                // Division, as in the reference: a reciprocal multiply can round
                // a last-bin coordinate across the strict upper boundary.
                V idx=add(__riscv_vfdiv_vf_f64m2(r,dr,n),-double(first),n);
                auto valid=__riscv_vmflt_vf_f64m2_b32(idx,double(nr-1),n);
                if(first)valid=__riscv_vmand_mm_b32(valid,__riscv_vmfge_vf_f64m2_b32(idx,0.,n),n);
                // Clamp before indexed loads, then zero the out-of-strip weight.
                V safe=__riscv_vfmin_vf_f64m2(idx,double(nr-2),n);
                auto j=__riscv_vfncvt_rtz_xu_f_w_u32m1(safe,n);
                V frac=sub(idx,__riscv_vfwcvt_f_xu_v_f64m2(j,n),n);
                j=__riscv_vsll_vx_u32m1(j,2,n);
                V vr0=gather(pr,j,n),vi0=gather(pi,j,n);
                V vr=fma_v(frac,sub(gather(pr+1,j,n),vr0,n),vr0,n);
                V vi=fma_v(frac,sub(gather(pi+1,j,n),vi0,n),vi0,n);
                V co,sn;cis(mul(r,scale,n),co,sn,n);
                V ar=sub(mul(vr,co,n),mul(vi,sn,n),n),ai=add(mul(vr,sn,n),mul(vi,co,n),n);
                V oldr=__riscv_vle64_v_f64m2(sr+p,n),oldi=__riscv_vle64_v_f64m2(si+p,n);
                __riscv_vse64_v_f64m2(sr+p,__riscv_vfadd_vv_f64m2_mu(valid,oldr,oldr,ar,n),n);
                __riscv_vse64_v_f64m2(si+p,__riscv_vfadd_vv_f64m2_mu(valid,oldi,oldi,ai,n),n);
                p+=int(n);
            }
        }
        for(int p=0;p<count;p++){re[base+p]=sr[p]/nm;im[base+p]=si[p]/nm;}
    }
}
extern "C" void bp_tiled(const double* x,const double* y,int np,const double* ap,int nm,
    const float* hr,const float* hi,int nr,double dr,double fref,double* re,double* im,int threads){
    bp_strip(x,y,np,ap,nm,hr,hi,nr,dr,fref,re,im,threads,0);
}
