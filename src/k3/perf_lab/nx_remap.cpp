// CPU equivalent of the NX complex range-angle remap. A plan stores only scene geometry.
// The natural spline derivatives are solved again for every spectrum.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include <omp.h>
#include <riscv_vector.h>
#include "nx_energy_view.hpp"
namespace {
struct Z{double r,i;};
inline Z plus(Z a,Z b){return {a.r+b.r,a.i+b.i};}
inline Z sub(Z a,Z b){return {a.r-b.r,a.i-b.i};}
inline Z times(double k,Z a){return {k*a.r,k*a.i};}
struct Axis{
    std::vector<double> x,h,den,up,lo,rhsL,rhsR;
    void factor(){
        const int n=x.size();h.resize(n-1);den.resize(n);lo.resize(n);up.resize(n);rhsL.resize(n);rhsR.resize(n);
        for(int j=0;j<n-1;j++){h[j]=x[j+1]-x[j];if(!(h[j]>0))throw 1;}
        for(int i=0;i<n;i++){
            const double lower=i==0?0:i==n-1?1:h[i],diag=i==0||i==n-1?2:2*(h[i-1]+h[i]);
            const double upper=i==n-1?0:i==0?1:h[i-1];
            den[i]=1./(diag-(i?lower*up[i-1]:0));up[i]=upper*den[i];lo[i]=lower*den[i];
            rhsL[i]=(i==0?0:i==n-1?3/h[i-1]:3*h[i]/h[i-1])*den[i];
            rhsR[i]=(i==n-1?0:i==0?3/h[i]:3*h[i-1]/h[i])*den[i];
        }
    }
    // Solve for independent natural-spline first derivatives in a strip of contiguous complex lanes.
    void lines(const Z* f,Z* d,int stride,int lanes)const{
        const int n=x.size();
        for(int i=0;i<n;i++){
            const auto* v=f+size_t(i)*stride;auto* o=d+size_t(i)*stride;
            for(int j=0;j<lanes;j++){
                Z b{0,0};if(i)b=sub(times(rhsL[i],sub(v[j],v[j-stride])),times(lo[i],o[j-stride]));
                if(i+1<n)b=plus(b,times(rhsR[i],sub(v[j+stride],v[j])));
                o[j]=b;
            }
        }
        for(int i=n-1;i-->0;){auto* o=d+size_t(i)*stride;
            for(int j=0;j<lanes;j++)o[j]=sub(o[j],times(up[i],o[j+stride]));}
    }
};
struct Entry{uint32_t pix,cell;double tx,ty;};
struct Selection {std::vector<int32_t> ids;std::vector<uint32_t> starts;std::vector<double> x,y;};
struct P{
    int na,nr,nx,ny,nt;bool spline,group,retarget;double v=0.,prf=0.,lambda=0.;
    Axis a,r;std::vector<Entry> e;std::vector<Z> da,dr,dar;
    std::vector<uint32_t> offsets,cells,pix,screen;std::vector<double> tx,ty;
    std::vector<uint32_t> range_start;
    std::weak_ptr<const Selection> recent_selection;
};
constexpr double pi=3.14159265358979323846;
Axis az_axis(int na,double v,double prf,double lambda){
    Axis a;a.x.reserve(na);
    for(int i=0;i<na;i++){
        double fa=double(i-na/2)/na*prf,q=fa*lambda/(2.*v),period=std::floor((q+1.)/2.);
        auto ang=std::asin((q+1.)-2.*period-1.)*180./pi+180.*period;if(!std::isfinite(ang))throw 1;
        a.x.push_back(ang);
    }
    a.factor();return a;
}
bool interval(const Axis& a,double q,bool spline,int& i,double& t){
    if(!std::isfinite(q)||q<a.x.front()||q>a.x.back()||(spline&&q==a.x.back()))return false;
    auto hi=spline?std::upper_bound(a.x.begin(),a.x.end(),q):std::lower_bound(a.x.begin(),a.x.end(),q);
    i=std::clamp(int(hi-a.x.begin())-1,0,int(a.x.size())-2);t=(q-a.x[i])/a.h[i];return true;
}
void herm(double t,double h,double* w){
    double t2=t*t,t3=t2*t;w[0]=2*t3-3*t2+1;w[1]=-2*t3+3*t2;
    w[2]=(t3-2*t2+t)*h;w[3]=(t3-t2)*h;
}
inline Z at4(const Z* f,const Z* df,int at,const double* w){
    return plus(plus(times(w[0],f[at]),times(w[1],f[at+1])),plus(times(w[2],df[at]),times(w[3],df[at+1])));
}
void group_cells(P& p){
    std::vector<int> lookup(size_t(p.na)*p.nr,-1);std::vector<uint32_t> counts;
    for(auto e:p.e){int& id=lookup[e.cell];if(id==-1){id=int(counts.size());counts.push_back(0);p.cells.push_back(e.cell);}counts[id]++;}
    p.offsets.resize(counts.size()+1);for(size_t i=0;i<counts.size();i++)p.offsets[i+1]=p.offsets[i]+counts[i];
    auto write=p.offsets;size_t n=p.e.size();p.pix.resize(n);p.screen.resize(n);p.tx.resize(n);p.ty.resize(n);
    for(auto e:p.e){size_t j=write[lookup[e.cell]]++;p.tx[j]=e.tx;p.ty[j]=e.ty;p.pix[j]=e.pix;
        p.screen[j]=(p.ny-1-e.pix/p.nx)*p.nx+e.pix%p.nx;}
    std::vector<Entry>().swap(p.e);
}
void fixed_range_angle_order(P& p){
    // During this one-time sort .cell holds the range bin and .tx the physical angle.
    // Include geometrically valid fan cells even when a particular velocity has no support there.
    std::sort(p.e.begin(),p.e.end(),[](const Entry& a,const Entry& b){return a.cell==b.cell?(a.tx==b.tx?a.pix<b.pix:a.tx<b.tx):a.cell<b.cell;});
    size_t n=p.e.size();p.pix.resize(n);p.screen.resize(n);p.tx.resize(n);p.ty.resize(n);p.range_start.resize(p.nr+1);
    size_t k=0;
    for(int r=0;r<p.nr;r++){p.range_start[r]=uint32_t(k);
        while(k<n&&p.e[k].cell==uint32_t(r)){auto e=p.e[k];p.pix[k]=e.pix;p.screen[k]=(p.ny-1-e.pix/p.nx)*p.nx+e.pix%p.nx;
            p.tx[k]=e.tx;p.ty[k]=e.ty;k++;}
    }
    p.range_start[p.nr]=uint32_t(k);std::vector<Entry>().swap(p.e);
}
void rebind(P& p,double v){
    Axis a=az_axis(p.na,v,p.prf,p.lambda);std::vector<uint32_t> starts,cells;
    starts.reserve(p.cells.capacity()+1);cells.reserve(p.cells.capacity());
    // Both axes are sorted. Per occupied range / Doppler cell, find the end of its
    // run by binary search. No per-pixel rewrite, approximate speed key or RF reuse.
    for(int r=0;r<p.nr;r++){
        size_t i=p.range_start[r],end=p.range_start[r+1];
        while(i<end){
            double q=p.tx[i],limit;uint32_t cell=UINT32_MAX;
            if(q<a.x.front())limit=a.x.front();
            else if(q>=a.x.back())limit=std::numeric_limits<double>::infinity();
            else{int j=int(std::upper_bound(a.x.begin(),a.x.end(),q)-a.x.begin())-1;
                limit=a.x[j+1];cell=uint32_t(j*p.nr+r);}
            starts.push_back(uint32_t(i));cells.push_back(cell);
            i=size_t(std::lower_bound(p.tx.begin()+i+1,p.tx.begin()+end,limit)-p.tx.begin());
        }
    }
    starts.push_back(uint32_t(p.pix.size()));
    p.a=std::move(a);p.cells.swap(cells);p.offsets.swap(starts);p.v=v;
}
// Convert four Hermite values/derivatives to polynomial coefficients once per occupied cell per frame.
inline void poly(const Z* a,Z* c){
    c[0]=a[0];c[1]=a[2];auto delta=sub(a[1],a[0]);
    c[2]=sub(sub(times(3.,delta),times(2.,a[2])),a[3]);c[3]=plus(plus(times(-2.,delta),a[2]),a[3]);
}
using V=vfloat64m2_t;
inline V vrow(V y,double c0,double c1,double c2,double c3,size_t vl){
    auto r=__riscv_vfmacc_vf_f64m2(__riscv_vfmv_v_f_f64m2(c2,vl),c3,y,vl);
    r=__riscv_vfmacc_vv_f64m2(__riscv_vfmv_v_f_f64m2(c1,vl),r,y,vl);
    return __riscv_vfmacc_vv_f64m2(__riscv_vfmv_v_f_f64m2(c0,vl),r,y,vl);
}
inline V surface(V x,V y,const double* c,size_t n){
    auto z=vrow(y,c[12],c[13],c[14],c[15],n);
    z=__riscv_vfmacc_vv_f64m2(vrow(y,c[8],c[9],c[10],c[11],n),x,z,n);
    z=__riscv_vfmacc_vv_f64m2(vrow(y,c[4],c[5],c[6],c[7],n),x,z,n);
    return __riscv_vfmacc_vv_f64m2(vrow(y,c[0],c[1],c[2],c[3],n),x,z,n);
}
void coefficients(const P& p,const Z* spec,size_t id,double* re,double* im){
    int cell=p.cells[id],nr=p.nr;double hx=p.a.h[cell/nr],hy=p.r.h[cell%nr];Z grid[4][4],trans[4][4];
    for(int a=0;a<4;a++){
        int i=cell+(a%2)*nr;auto f=a<2?spec:p.da.data(),d=a<2?p.dr.data():p.dar.data();
        Z row[4]={f[i],f[i+1],times(hy,d[i]),times(hy,d[i+1])};if(a>=2)for(auto& z:row)z=times(hx,z);
        poly(row,grid[a]);
    }
    for(int j=0;j<4;j++){
        Z col[4]={grid[0][j],grid[1][j],grid[2][j],grid[3][j]};poly(col,trans[j]);
        for(int a=0;a<4;a++){re[4*a+j]=trans[j][a].r;im[4*a+j]=trans[j][a].i;}
    }
}
void group_eval(const P& p,const Z* spec,Z* dst,size_t id,bool compact,double* power,double* maximum,int* unusual){
    if(p.cells[id]==UINT32_MAX){
        for(size_t j=p.offsets[id];j<p.offsets[id+1];j++){dst[compact?j:p.pix[j]]={0.,0.};if(power)power[j]=0.;}
        return;
    }
    int cell=p.cells[id],nr=p.nr;double hx=p.a.h[cell/nr],re[16],im[16];coefficients(p,spec,id,re,im);
    auto data=reinterpret_cast<double*>(dst);
    auto lane_max=__riscv_vfmv_v_f_f64m1(0.,1);
    for(uint32_t j=p.offsets[id],end=p.offsets[id+1];j<end;){
        size_t n=__riscv_vsetvl_e64m2(end-j);auto x=__riscv_vle64_v_f64m2(p.tx.data()+j,n),y=__riscv_vle64_v_f64m2(p.ty.data()+j,n);
        if(p.retarget)x=__riscv_vfmul_vf_f64m2(__riscv_vfsub_vf_f64m2(x,p.a.x[cell/nr],n),1./hx,n);
        auto a=surface(x,y,re,n),b=surface(x,y,im,n);
        if(power){
            auto mag=__riscv_vfmax_vv_f64m2(__riscv_vfabs_v_f64m2(a,n),__riscv_vfabs_v_f64m2(b,n),n);
            auto exceptional=__riscv_vmor_mm_b32(__riscv_vmflt_vf_f64m2_b32(mag,0.,n),__riscv_vmfgt_vf_f64m2_b32(mag,1e142,n),n);
            auto tiny=__riscv_vmand_mm_b32(__riscv_vmfgt_vf_f64m2_b32(mag,0.,n),__riscv_vmflt_vf_f64m2_b32(mag,1e-142,n),n);
            auto s=__riscv_vfmacc_vv_f64m2(__riscv_vfmul_vv_f64m2(a,a,n),b,b,n);
            exceptional=__riscv_vmor_mm_b32(exceptional,__riscv_vmor_mm_b32(tiny,__riscv_vmfne_vv_f64m2_b32(s,s,n),n),n);
            if(__riscv_vfirst_m_b32(exceptional,n)>=0)*unusual=1;
            __riscv_vse64_v_f64m2(power+j,s,n);lane_max=__riscv_vfredmax_vs_f64m2_f64m1(s,lane_max,n);
        }
        if(compact){__riscv_vsse64_v_f64m2(data+2ull*j,16,a,n);__riscv_vsse64_v_f64m2(data+2ull*j+1,16,b,n);}
        else{auto ix=__riscv_vsll_vx_u32m1(__riscv_vle32_v_u32m1(p.pix.data()+j,n),4,n);
            __riscv_vsuxei32_v_f64m2(data,ix,a,n);__riscv_vsuxei32_v_f64m2(data+1,ix,b,n);}
        j+=uint32_t(n);
    }
    if(power)*maximum=std::max(*maximum,__riscv_vfmv_f_s_f64m1_f64(lane_max));
}
struct Coeff {double re[16],im[16];};
struct Energy {
    P* plan;NxEnergyView view;std::vector<Coeff> coeff;std::vector<NxEnergySpan> spans;std::vector<double> powers;std::vector<float> powers32;
    bool lazy=false,fallback=false;std::vector<uint8_t> full;
    std::shared_ptr<const Selection> selection;const int32_t* selection_key=nullptr;uint64_t selected_evals=0;
    explicit Energy(P* p,bool narrow,bool defer=false):plan(p),coeff(p->cells.size()),spans(p->cells.size()),powers(narrow?0:p->pix.size()),powers32(narrow?p->pix.size():0),lazy(defer),full(defer?p->cells.size():0){
        for(size_t k=0;k<spans.size();k++)spans[k]={p->offsets[k],p->offsets[k+1],0.,0.};
        view.owner=this;view.size=int(p->pix.size());view.nspan=int(spans.size());view.spans=spans.data();view.powers=narrow?nullptr:powers.data();view.powers32=narrow?powers32.data():nullptr;
    }
};
inline double exact_polynomial(const double* c,double x,double y){
    auto row=[&](int i){return std::fma(std::fma(std::fma(c[i+3],y,c[i+2]),y,c[i+1]),y,c[i]);};
    return std::fma(x,std::fma(x,std::fma(x,row(12),row(8)),row(4)),row(0));
}
double energy_magnitude(const void* ptr,int j){
    const auto& f=*static_cast<const Energy*>(ptr);const auto& p=*f.plan;
    size_t k=std::upper_bound(p.offsets.begin(),p.offsets.end(),uint32_t(j))-p.offsets.begin()-1;
    const auto& c=f.coeff[k];double x=p.tx[j],y=p.ty[j];
    double v=std::hypot(exact_polynomial(c.re,x,y),exact_polynomial(c.im,x,y));return std::isfinite(v)?v:0.;
}
void copy_energy_complex(const void* ptr,double* out){
    const auto& f=*static_cast<const Energy*>(ptr);const auto& p=*f.plan;
    #pragma omp parallel for num_threads(p.nt) schedule(guided,16)
    for(size_t k=0;k<f.spans.size();k++){
        const auto& c=f.coeff[k];
        for(uint32_t j=p.offsets[k],end=p.offsets[k+1];j<end;){
            size_t n=__riscv_vsetvl_e64m2(end-j);
            auto x=__riscv_vle64_v_f64m2(p.tx.data()+j,n),y=__riscv_vle64_v_f64m2(p.ty.data()+j,n);
            __riscv_vsse64_v_f64m2(out+2ull*j,16,surface(x,y,c.re,n),n);
            __riscv_vsse64_v_f64m2(out+2ull*j+1,16,surface(x,y,c.im,n),n);j+=uint32_t(n);
        }
    }
}
void energy_values(Energy& f,size_t k,double& peak,int& exceptional){
    auto& p=*f.plan;auto& c=f.coeff[k];auto& span=f.spans[k];
    auto hi=__riscv_vfmv_v_f_f64m1(0.,1),lo=__riscv_vfmv_v_f_f64m1(std::numeric_limits<double>::infinity(),1);
    for(uint32_t j=span.begin;j<span.end;){
        size_t n=__riscv_vsetvl_e64m2(span.end-j);auto x=__riscv_vle64_v_f64m2(p.tx.data()+j,n),y=__riscv_vle64_v_f64m2(p.ty.data()+j,n);
        auto a=surface(x,y,c.re,n),b=surface(x,y,c.im,n);
        auto s=__riscv_vfmacc_vv_f64m2(__riscv_vfmul_vv_f64m2(a,a,n),b,b,n);
        // The ordinary path uses powers only in their safe normal range. Detect
        // underflow before squaring as well as NaN, infinity and large values.
        auto m=__riscv_vfmax_vv_f64m2(__riscv_vfabs_v_f64m2(a,n),__riscv_vfabs_v_f64m2(b,n),n);
        auto tiny=__riscv_vmand_mm_b32(__riscv_vmfgt_vf_f64m2_b32(m,0.,n),__riscv_vmflt_vf_f64m2_b32(m,1.e-142,n),n);
        auto bad=__riscv_vmor_mm_b32(tiny,__riscv_vmor_mm_b32(__riscv_vmfgt_vf_f64m2_b32(m,1.e142,n),__riscv_vmfne_vv_f64m2_b32(s,s,n),n),n);
        if(__riscv_vfirst_m_b32(bad,n)>=0)exceptional=1;
        if(f.view.powers32)__riscv_vse32_v_f32m1(f.powers32.data()+j,__riscv_vfncvt_f_f_w_f32m1(s,n),n);
        else __riscv_vse64_v_f64m2(f.powers.data()+j,s,n);
        hi=__riscv_vfredmax_vs_f64m2_f64m1(s,hi,n);lo=__riscv_vfredmin_vs_f64m2_f64m1(s,lo,n);j+=uint32_t(n);
    }
    span.lo=__riscv_vfmv_f_s_f64m1_f64(lo);span.hi=__riscv_vfmv_f_s_f64m1_f64(hi);peak=std::max(peak,span.hi);
}
// For a cubic on [0,1], these are its Bernstein control points. The convex
// hull of the 4x4 vector controls contains every complex sample in the cell.
inline void bernstein4(const double* s,int stride,double* out,int step){
    double a=s[0],b=s[stride],c=s[2*stride],d=s[3*stride];
    out[0]=a;out[step]=a+b/3.;out[2*step]=a+(2.*b+c)/3.;out[3*step]=((a+b)+c)+d;
}
inline void controls(const double* c,double* out){
    double temp[16];for(int i=0;i<4;i++)bernstein4(c+4*i,1,temp+4*i,1);
    for(int i=0;i<4;i++)bernstein4(temp+i,4,out+i,4);
}
void energy_bounds(Energy& f,size_t k,double& witness,int& bad,int& nonzero){
    auto& p=*f.plan;auto& c=f.coeff[k];auto& sp=f.spans[k];
    double mass=0.;for(int i=0;i<16;i++)mass+=std::abs(c.re[i])+std::abs(c.im[i]);
    // Outside this range take the original binary64 path, including its
    // exceptional-magnitude handling. Every coefficient is checked each frame.
    if(!std::isfinite(mass)||mass>1e16||(mass>0.&&mass<1e-100)){bad=1;return;}
    if(mass==0.){sp.lo=sp.hi=0.;return;}
    nonzero=1;double re[16],im[16];controls(c.re,re);controls(c.im,im);
    double rl=re[0],rh=rl,il=im[0],ih=il,top=0.;
    for(int i=0;i<16;i++){rl=std::min(rl,re[i]);rh=std::max(rh,re[i]);il=std::min(il,im[i]);ih=std::max(ih,im[i]);top=std::max(top,re[i]*re[i]+im[i]*im[i]);}
    // At most two short basis transforms and six Horner FMAs on coordinates
    // in [0,1]. The outward allowance exceeds 400 binary64 unit roundoffs
    // times the coefficient 1-norm, also covering sqrt, sum and power rounding.
    double pad=1e-13*mass+1e-145;
    double lo=std::max(0.,std::hypot(std::max({0.,rl,-rh}),std::max({0.,il,-ih}))-pad),
           hi=std::sqrt(top)+pad;
    sp.lo=lo*lo*(1.-1e-13);sp.hi=hi*hi*(1.+1e-13)+1e-290;
    uint32_t j=sp.begin+(sp.end-sp.begin)/2;double x=p.tx[j],y=p.ty[j];
    double a=exact_polynomial(c.re,x,y),b=exact_polynomial(c.im,x,y);
    witness=std::max(witness,std::fma(b,b,a*a));
}
void ensure_cell(const void* owner,int k){
    auto& f=*const_cast<Energy*>(static_cast<const Energy*>(owner));
    if(f.full[k])return;
    double peak=0.;int exc=0;energy_values(f,k,peak,exc);f.full[k]=1;
}
void ensure_samples(const void* owner,const int32_t* ids,int count){
    auto& f=*const_cast<Energy*>(static_cast<const Energy*>(owner));const auto& p=*f.plan;
    const auto* s=f.selection.get();uint64_t changed=0;
    if(!ids||!s||ids!=f.selection_key||count!=int(s->ids.size())||!std::equal(s->ids.begin(),s->ids.end(),ids)){
        #pragma omp parallel for num_threads(p.nt) schedule(guided,16)
        for(int k=0;k<f.view.nspan;k++)ensure_cell(owner,k);
    }else{
        #pragma omp parallel for num_threads(p.nt) schedule(guided,16) reduction(+:changed)
        for(int k=0;k<f.view.nspan;k++){
            if(f.full[k])continue;
            const auto& c=f.coeff[k];uint32_t j=s->starts[k],end=s->starts[k+1];changed+=end-j;
            for(;j<end;){
                size_t n=__riscv_vsetvl_e64m2(end-j);auto x=__riscv_vle64_v_f64m2(s->x.data()+j,n),y=__riscv_vle64_v_f64m2(s->y.data()+j,n);
                auto a=surface(x,y,c.re,n),b=surface(x,y,c.im,n);
                auto power=__riscv_vfmacc_vv_f64m2(__riscv_vfmul_vv_f64m2(a,a,n),b,b,n);
                auto ix=__riscv_vsll_vx_u32m1(__riscv_vle32_v_u32m1(reinterpret_cast<const uint32_t*>(s->ids.data()+j),n),2,n);
                __riscv_vsuxei32_v_f32m1(f.powers32.data(),ix,__riscv_vfncvt_f_f_w_f32m1(power,n),n);j+=uint32_t(n);
            }
        }
    }
    f.selected_evals+=changed;
}
}
static void* create_lut(int na,int nr,double v,double prf,double spacing,int nt,int spline,int* shape,
                        double R,double lambda,bool contract){
    if(na<4||nr<4||na>32768||nr>32768||int64_t(na)*nr>INT32_MAX||!(v>0.)||!std::isfinite(v)||!(prf>0.)||!std::isfinite(prf)||
       !(spacing>=.005&&spacing<=10.)||nt<1||nt>64||!shape||!std::isfinite(R)||!(R>0.)||
       !std::isfinite(lambda)||!(lambda>0.))return nullptr;
    double cols=std::floor(2*R/spacing+.5)+1,rows=std::floor(R/spacing+.5)+1;
    if(rows<2||cols<2||cols*rows>=INT32_MAX||(contract&&cols*rows>16000000))return nullptr;
    try{
        auto p=std::make_unique<P>();p->na=na;p->nr=nr;p->nt=nt;p->spline=bool(spline);p->group=spline==2||spline==3;p->retarget=spline==3;p->prf=prf;
        p->lambda=lambda;
        // Reproduce the one-based NX display axis and its original rounding only
        // for the historical preset. The physical positive-beat FFT has DC at k=0.
        constexpr double fs=2.25e7,c=3.e8,slope=fs*c/(2.*40.);
        for(int i=0;i<nr;i++)p->r.x.push_back(contract?i*(R/nr):-(double(i+1)/nr)*fs/(-slope)*c/2.);
        p->r.factor();if(!p->retarget){p->a=az_axis(na,v,prf,lambda);p->v=v;}
        int nx=p->nx=int(cols),ny=p->ny=int(rows);
        p->e.reserve(size_t(nx)*ny*53/100);
        for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){
            double ax=-R+(nx-1-x)*spacing,ay=y*spacing,ar=std::sqrt(ax*ax+ay*ay);
            if(ar<=1e-12||ar>R)continue;
            double aq=std::asin(ax/ar)*180./pi;
            if(aq< -60.||aq>60.)continue;
            int a,r;double tx,ty;if(!interval(p->r,ar,p->spline,r,ty))continue;
            if(p->retarget)p->e.push_back({uint32_t(y*nx+x),uint32_t(r),aq,ty});
            else if(interval(p->a,aq,p->spline,a,tx))p->e.push_back({uint32_t(y*nx+x),uint32_t(a*nr+r),tx,ty});
        }
        if(p->spline){size_t n=size_t(na)*nr;p->da.resize(n);p->dr.resize(n);p->dar.resize(n);}
        if(p->retarget){fixed_range_angle_order(*p);rebind(*p,v);}else if(p->group)group_cells(*p);
        shape[0]=ny;shape[1]=nx;return p.release();
    }catch(...){return nullptr;}
}
extern "C" void* nx_lut_create(int na,int nr,double v,double prf,double spacing,int nt,int spline,int* shape){
    return create_lut(na,nr,v,prf,spacing,nt,spline,shape,40.,3.e8/7.6e10,false);
}
extern "C" void* nx_lut_create_profile(int na,int nr,double v,double prf,double spacing,int nt,int spline,
                                        int* shape,double range_span,double wavelength){
    return create_lut(na,nr,v,prf,spacing,nt,spline,shape,range_span,wavelength,true);
}
extern "C" uint64_t nx_lut_bytes(void* h){
    const auto& p=*static_cast<P*>(h);return p.e.capacity()*sizeof(Entry)+(p.da.size()+p.dr.size()+p.dar.size())*sizeof(Z)+
        uint64_t(p.na+p.nr)*7*sizeof(double)+(p.range_start.capacity()+p.pix.capacity()+p.screen.capacity()+p.cells.capacity()+p.offsets.capacity())*sizeof(uint32_t)+(p.tx.capacity()+p.ty.capacity())*sizeof(double);
}
extern "C" void nx_lut_free(void* h){delete static_cast<P*>(h);}
extern "C" int nx_set_velocity(void* h,double v){
    auto& p=*static_cast<P*>(h);if(!p.retarget||!(v>0.)||!std::isfinite(v))return -1;
    if(p.v==v)return 0;
    try{rebind(p,v);return 1;}catch(...){return -1;}
}
extern "C" int nx_active_count(void* h){const auto& p=*static_cast<P*>(h);return int(p.group?p.pix.size():p.e.size());}
extern "C" void nx_screen_indices(void* h,int32_t* ids){
    const auto& p=*static_cast<P*>(h);
    if(p.group){std::copy(p.screen.begin(),p.screen.end(),ids);return;}
    for(size_t i=0;i<p.e.size();i++){
        int pos=p.e[i].pix;ids[i]=(p.ny-1-pos/p.nx)*p.nx+pos%p.nx;
    }
}
extern "C" void nx_scatter_gray(void* h,const uint8_t* active,uint8_t* out){
    const auto& p=*static_cast<P*>(h);
    #pragma omp parallel num_threads(p.nt)
    {
        #pragma omp for schedule(static)
        for(int i=0;i<p.nx*p.ny;i++)out[i]=0;
        if(p.group){
            #pragma omp for schedule(static)
            for(size_t i=0;i<p.screen.size();i++)out[p.screen[i]]=active[i];
        }else{
            #pragma omp for schedule(static)
            for(size_t i=0;i<p.e.size();i++){int pos=p.e[i].pix;out[(p.ny-1-pos/p.nx)*p.nx+pos%p.nx]=active[i];}
        }
    }
}
// The standalone imager owns a zero-seeded output with immutable geometry.
// Every active pixel is overwritten on every frame; outside pixels stay zero.
extern "C" void nx_scatter_fixed_gray(void* h,const uint8_t* active,uint8_t* out){
    const auto& p=*static_cast<P*>(h);
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(size_t i=0;i<p.screen.size();i++)out[p.screen[i]]=active[i];
}
static void eval_remap(void* h,const Z* spec,Z* dst,bool compact,double* power=nullptr,double* result=nullptr){
    auto& p=*static_cast<P*>(h);const int n=p.nx*p.ny,nr=p.nr;
    double maximum=0.;int unusual=0;
    #pragma omp parallel num_threads(p.nt) reduction(max:maximum) reduction(|:unusual)
    {
        if(!compact){
            #pragma omp for schedule(static)
            for(int i=0;i<n;i++)dst[i]={0.,0.};
        }
        if(p.spline){
            #pragma omp for schedule(static)
            for(int r=0;r<nr;r+=32)p.a.lines(spec+r,p.da.data()+r,nr,std::min(32,nr-r));
            #pragma omp for schedule(static)
            for(int j=0;j<p.na;j++){
                int k=j*nr;p.r.lines(spec+k,p.dr.data()+k,1,1);p.r.lines(p.da.data()+k,p.dar.data()+k,1,1);
            }
        }
        if(p.group){
            #pragma omp for schedule(guided,16)
            for(size_t c=0;c<p.cells.size();c++)group_eval(p,spec,dst,c,compact,power,&maximum,&unusual);
        }else{
          #pragma omp for schedule(static)
          for(size_t i=0;i<p.e.size();i++){
            auto e=p.e[i];int k=e.cell;double x=e.tx,y=e.ty;
            size_t ix=compact?i:e.pix;
            if(!p.spline)dst[ix]=plus(plus(times((1-x)*(1-y),spec[k]),times(x*(1-y),spec[k+nr])),
                                          plus(times((1-x)*y,spec[k+1]),times(x*y,spec[k+nr+1])));
            else{
                double a[4],r[4];herm(x,p.a.h[k/nr],a);herm(y,p.r.h[k%nr],r);
                auto z0=at4(spec,p.dr.data(),k,r),z1=at4(spec,p.dr.data(),k+nr,r);
                auto u0=at4(p.da.data(),p.dar.data(),k,r),u1=at4(p.da.data(),p.dar.data(),k+nr,r);
                dst[ix]=plus(plus(times(a[0],z0),times(a[1],z1)),plus(times(a[2],u0),times(a[3],u1)));
            }
          }
        }
    }
    if(result){result[0]=unusual?-1.:maximum;}
}
extern "C" void nx_lut_exec(void* h,const Z* spec,Z* dst){eval_remap(h,spec,dst,false);}
extern "C" void nx_lut_compact(void* h,const Z* spec,Z* dst){eval_remap(h,spec,dst,true);}
extern "C" int nx_compact_power(void* h,const Z* spec,Z* dst,double* power,double* maximum){
    if(!static_cast<P*>(h)->group)return -1;
    eval_remap(h,spec,dst,true,power,maximum);return 0;
}
static void* energy_create(void* h,bool narrow,bool lazy=false){
    auto* p=static_cast<P*>(h);if(!p||!p->group||p->retarget||p->pix.empty())return nullptr;
    try{
        if(lazy&&(p->pix.size()>UINT32_MAX/4||!std::all_of(p->tx.begin(),p->tx.end(),[](double x){return x>=0.&&x<=1.;})||!std::all_of(p->ty.begin(),p->ty.end(),[](double x){return x>=0.&&x<=1.;})))return nullptr;
        auto f=std::make_unique<Energy>(p,narrow,lazy);f->view.exact_magnitude=energy_magnitude;f->view.copy_complex=copy_energy_complex;return f.release();
    }catch(...){return nullptr;}
}
extern "C" void* nx_energy_create(void* h){return energy_create(h,false);}
extern "C" void* nx_energy_create32(void* h){return energy_create(h,true);}
extern "C" void* nx_energy_deferred(void* h){return energy_create(h,true,true);}
extern "C" int nx_energy_select(void* h,const int32_t* ids,int n){
    auto f=static_cast<Energy*>(h);if(!f||!f->lazy||!ids||n<0||n>f->view.size)return -1;
    try{auto& p=*f->plan;auto share=p.recent_selection.lock();
        if(!share||int(share->ids.size())!=n||!std::equal(share->ids.begin(),share->ids.end(),ids)){
            auto s=std::make_shared<Selection>();s->ids.assign(ids,ids+n);s->x.resize(n);s->y.resize(n);s->starts.resize(p.cells.size()+1);
            for(int j=0;j<n;j++){if(ids[j]<0||ids[j]>=f->view.size||(j&&ids[j]<=ids[j-1]))return -1;s->x[j]=p.tx[ids[j]];s->y[j]=p.ty[ids[j]];}
            int j=0;for(size_t k=0;k<p.cells.size();k++){s->starts[k]=j;while(j<n&&uint32_t(ids[j])<p.offsets[k+1])j++;}s->starts.back()=n;
            share=s;p.recent_selection=s;
        }f->selection=share;f->selection_key=ids;return 0;
    }catch(...){return -1;}
}
extern "C" const NxEnergyView* nx_energy_view(const void* h){return &static_cast<const Energy*>(h)->view;}
extern "C" uint64_t nx_energy_bytes(const void* h){
    const auto& f=*static_cast<const Energy*>(h);return sizeof(Energy)+f.powers.size()*sizeof(double)+f.powers32.size()*sizeof(float)+f.coeff.size()*sizeof(Coeff)+f.spans.size()*sizeof(NxEnergySpan)+f.full.size();
}
extern "C" void nx_energy_deferred_stats(const void* h,uint64_t* out){
    const auto& f=*static_cast<const Energy*>(h);uint64_t np=0,nc=0;for(size_t k=0;k<f.full.size();k++)if(f.full[k]){nc++;np+=f.spans[k].end-f.spans[k].begin;}
    auto s=f.selection.get();out[0]=nc;out[1]=np;out[2]=f.selected_evals;out[3]=f.fallback;out[4]=f.spans.size();
    out[5]=s?(s->ids.size()*sizeof(int32_t)+s->starts.size()*sizeof(uint32_t)+(s->x.size()+s->y.size())*sizeof(double)):0;
}
extern "C" void nx_energy_free(void* h){delete static_cast<Energy*>(h);}
extern "C" int nx_energy_run(void* h,const Z* spec){
    if(!h||!spec)return -1;
    auto& f=*static_cast<Energy*>(h);auto& p=*f.plan;int nr=p.nr;double peak=0.;int exceptional=0,nonzero=0;f.view.ready=0;
    f.fallback=false;f.selected_evals=0;f.view.ensure_cell=nullptr;f.view.ensure_samples=nullptr;std::fill(f.full.begin(),f.full.end(),uint8_t(0));
    #pragma omp parallel num_threads(p.nt) reduction(max:peak) reduction(|:exceptional,nonzero)
    {
        #pragma omp for schedule(static)
        for(int r=0;r<nr;r+=32)p.a.lines(spec+r,p.da.data()+r,nr,std::min(32,nr-r));
        #pragma omp for schedule(static)
        for(int j=0;j<p.na;j++){
            int k=j*nr;p.r.lines(spec+k,p.dr.data()+k,1,1);p.r.lines(p.da.data()+k,p.dar.data()+k,1,1);
        }
        #pragma omp for schedule(guided,16)
        for(size_t k=0;k<f.spans.size();k++){auto& c=f.coeff[k];coefficients(p,spec,k,c.re,c.im);
            if(f.lazy)energy_bounds(f,k,peak,exceptional,nonzero);else energy_values(f,k,peak,exceptional);}
    }
    if(f.lazy){
        if(exceptional||(nonzero&&peak<1e-24)){
            f.fallback=true;exceptional=0;peak=0.;
            #pragma omp parallel for num_threads(p.nt) schedule(guided,16) reduction(max:peak) reduction(|:exceptional)
            for(size_t k=0;k<f.spans.size();k++){energy_values(f,k,peak,exceptional);f.full[k]=1;}
        }else{f.view.ensure_cell=ensure_cell;f.view.ensure_samples=ensure_samples;}
    }
    f.view.top=exceptional?-1.:peak;f.view.ready=1;return 0;
}
extern "C" int nx_energy_copy(const void* h,double* out){
    auto f=static_cast<const Energy*>(h);if(!f||!f->view.ready||!out)return -1;
    copy_energy_complex(f,out);return 0;
}
