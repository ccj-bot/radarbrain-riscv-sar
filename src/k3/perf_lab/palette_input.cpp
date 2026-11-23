// Prepare a palette-index frame directly for the existing RGB detector. All array plans are geometry-only.
// The 11-bit separable resize and its staged rounding follow OpenCV 4.10 INTER_LINEAR (CV_8U).
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <omp.h>
#include <riscv_vector.h>
namespace {
struct Axis{int p,q,a,b;};
struct RowPair{std::vector<uint16_t> x,y;};
struct Plan {
    int h,w,rot,size,oh,ow,nw,nh,left,top,nt;
    std::vector<Axis> xs,ys;
    std::vector<Axis> chroma_x,chroma_y;
    std::vector<uint32_t> palette;
    std::vector<RowPair> scratch;
    std::array<float,256> norm;
    cv::Mat rgb,rotated,resized;
};
Axis coords(int dest,int src,int dst,bool horizontal){
    // Use the same reciprocal sequence as cv::resize(dsize=...), including float half-pixel position.
    double scale=1./(double(dst)/src);
    float p=float((dest+.5)*scale-.5);int i=int(std::floor(p));float f=p-i;
    if(horizontal&&(i<0||i>=src-1)){i=std::clamp(i,0,src-1);f=0;}
    return {std::clamp(i,0,src-1),std::clamp(i+1,0,src-1),int(std::nearbyint((1.f-f)*2048)),int(std::nearbyint(f*2048))};
}
// Horizontal half-results fit in 15 bits. Row keys live for one call only:
// rolling the scratch over vertically adjacent samples never reuses a previous frame.
template<class Read> void separable(Plan& p,Read read,float* out){
    const size_t plane=size_t(p.ow)*p.oh;
    #pragma omp parallel num_threads(p.nt)
    {
        int tid=omp_get_thread_num(),nth=omp_get_num_threads(),k0=-1,k1=-1;
        auto& pair=p.scratch[tid];auto u=pair.x.data(),v=pair.y.data();
        auto horizontal=[&](uint16_t* dst,int row){
            for(int i=0;i<p.nw;i++){
                const auto& x=p.xs[i];uint32_t a=read(row+x.p),b=read(row+x.q);
                for(int c=0;c<3;c++){
                    dst[c*p.nw+i]=uint16_t(((a&255u)*x.a+(b&255u)*x.b)>>4);a>>=8;b>>=8;
                }
            }
        };
        for(int yy=p.nh*tid/nth;yy<p.nh*(tid+1)/nth;yy++){
            const auto& y=p.ys[yy];
            if(k0!=y.p){
                if(k1==y.p){std::swap(u,v);std::swap(k0,k1);}
                else{horizontal(u,y.p);k0=y.p;}
            }
            uint16_t* bot=u;
            if(y.p!=y.q){if(k1!=y.q){horizontal(v,y.q);k1=y.q;}bot=v;}
            for(int c=0;c<3;c++){
                const uint16_t* a=u+c*p.nw;const uint16_t* b=bot+c*p.nw;
                float* dst=out+c*plane+size_t(yy+p.top)*p.ow+p.left;
                for(int x=0;x<p.nw;){
                    size_t n=__riscv_vsetvl_e16m2(p.nw-x);
                    auto t=__riscv_vmulhu_vx_u16m2(__riscv_vle16_v_u16m2(a+x,n),y.a,n);
                    auto s=__riscv_vmulhu_vx_u16m2(__riscv_vle16_v_u16m2(b+x,n),y.b,n);
                    auto level=__riscv_vsrl_vx_u16m2(__riscv_vadd_vx_u16m2(__riscv_vadd_vv_u16m2(t,s,n),2,n),2,n);
                    auto z=__riscv_vluxei16_v_f32m4(p.norm.data(),__riscv_vsll_vx_u16m2(level,2,n),n);
                    __riscv_vse32_v_f32m4(dst+x,z,n);x+=int(n);
                }
            }
        }
    }
}
inline int mix(int a,int b,int c,int d,const Axis& x,const Axis& y){
    int top=((a*x.a+b*x.b)>>4),bottom=((c*x.a+d*x.b)>>4);
    return (((top*y.a)>>16)+((bottom*y.b)>>16)+2)>>2;
}
template<class Read> void fused(const Plan& p,Read read,float* out){
    size_t plane=size_t(p.ow)*p.oh;
    #pragma omp parallel for schedule(static) num_threads(p.nt)
    for(int yy=0;yy<p.nh;yy++){
        const auto& y=p.ys[yy];
        float* d=out+size_t(yy+p.top)*p.ow+p.left;
        for(int i=0;i<p.nw;i++){
            const auto& x=p.xs[i];uint32_t a=read(y.p+x.p),b=read(y.p+x.q),c=read(y.q+x.p),e=read(y.q+x.q);
            for(int ch=0;ch<3;ch++){
                d[i+ch*plane]=p.norm[mix(a&255,b&255,c&255,e&255,x,y)];a>>=8;b>>=8;c>>=8;e>>=8;
            }
        }
    }
}
template<class Idx> void eager(Plan& p,const Idx* in,float* out){
    size_t plane=size_t(p.ow)*p.oh;
    p.rgb.create(p.h,p.w,CV_8UC3);
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int y=0;y<p.h;y++){
        auto dst=p.rgb.ptr<uint8_t>(y);const auto row=in+size_t(y)*p.w;
        for(int x=0;x<p.w;x++){
            auto c=p.palette[row[x]];dst[3*x]=uint8_t(c);dst[3*x+1]=uint8_t(c>>8);dst[3*x+2]=uint8_t(c>>16);
        }
    }
    const cv::Mat* im=&p.rgb;
    if(p.rot){int code=p.rot==90?cv::ROTATE_90_CLOCKWISE:p.rot==180?cv::ROTATE_180:cv::ROTATE_90_COUNTERCLOCKWISE;cv::rotate(p.rgb,p.rotated,code);im=&p.rotated;}
    cv::resize(*im,p.resized,cv::Size(p.nw,p.nh),0.,0.,cv::INTER_LINEAR);
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int yy=0;yy<p.nh;yy++){
        auto* row=p.resized.ptr<uint8_t>(yy);float* d=out+size_t(yy+p.top)*p.ow+p.left;
        for(int x=0;x<p.nw;){
            size_t n=__riscv_vsetvl_e8m1(p.nw-x);
            auto v=__riscv_vlseg3e8_v_u8m1x3(row+3*x,n);
            auto write=[&](uint8_t c,vuint8m1_t b){
                auto ix=__riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(b,n),2,n);
                __riscv_vse32_v_f32m4(d+c*plane+x,__riscv_vluxei16_v_f32m4(p.norm.data(),ix,n),n);
            };
            write(0,__riscv_vget_v_u8m1x3_u8m1(v,0));write(1,__riscv_vget_v_u8m1x3_u8m1(v,1));write(2,__riscv_vget_v_u8m1x3_u8m1(v,2));x+=int(n);
        }
    }
}
}
extern "C" void* pi_create_crop(int h,int w,int rot,int size,int oh,int ow,int nt,const uint8_t* pal,int levels){
    if(w<1||h<1||size<1||size>8192||ow<1||oh<1||ow>size||oh>size||int64_t(w)*h>INT32_MAX||nt<1||levels<1||levels>65536||!(rot==0||rot==90||rot==180||rot==270))return nullptr;
    try{
        auto p=std::make_unique<Plan>();p->w=w;p->h=h;p->rot=rot;p->size=size;p->nt=nt;p->ow=ow;p->oh=oh;
        int rw=(rot==90||rot==270)?h:w,rh=(rot==90||rot==270)?w:h;
        double ratio=std::min(double(size)/rw,double(size)/rh);
        p->nw=int(std::nearbyint(rw*ratio));p->nh=int(std::nearbyint(rh*ratio));
        if(p->nw<1||p->nh<1)return nullptr;
        p->left=int(std::nearbyint((size-p->nw)*.5-.1));p->top=int(std::nearbyint((size-p->nh)*.5-.1));
        p->left-=(size-ow)/2;p->top-=(size-oh)/2;
        if(p->left<0||p->top<0||p->left+p->nw>ow||p->top+p->nh>oh)return nullptr;
        int sx=rot==0?1:rot==90?-w:rot==180?-1:w,sy=rot==0?w:rot==90?1:rot==180?-w:-1;
        // Keep both row and column offsets nonnegative, avoiding out-of-array intermediate pointers.
        int bx=sx<0?-(rw-1)*sx:0,by=sy<0?-(rh-1)*sy:0;
        for(int i=0;i<p->nw;i++){auto a=coords(i,rw,p->nw,true);a.p=bx+a.p*sx;a.q=bx+a.q*sx;p->xs.push_back(a);}
        for(int i=0;i<p->nh;i++){auto a=coords(i,rh,p->nh,false);a.p=by+a.p*sy;a.q=by+a.q*sy;p->ys.push_back(a);}
        if(w%2==0&&h%2==0){
            auto chroma=[&](int i){return (i/w/2)*(w/2)+(i%w)/2;};
            for(auto x:p->xs){x.p=chroma(x.p);x.q=chroma(x.q);p->chroma_x.push_back(x);}
            for(auto y:p->ys){y.p=chroma(y.p);y.q=chroma(y.q);p->chroma_y.push_back(y);}
        }
        p->palette.resize(levels<=256?256:65536);
        for(int i=0;i<levels;i++)p->palette[i]=uint32_t(pal[i*3])|(uint32_t(pal[i*3+1])<<8)|(uint32_t(pal[i*3+2])<<16);
        for(int i=0;i<256;i++)p->norm[i]=float(i)/255.f;
        p->scratch.resize(nt);
        for(auto& r:p->scratch){r.x.resize(size_t(3)*p->nw);r.y.resize(size_t(3)*p->nw);}
        return p.release();
    }catch(...){return nullptr;}
}
extern "C" void* pi_create(int h,int w,int rot,int size,int nt,const uint8_t* pal,int levels){
    return pi_create_crop(h,w,rot,size,size,size,nt,pal,levels);
}
extern "C" void pi_free(void* p){delete static_cast<Plan*>(p);}
// The prepared tensor carries normalized RGB bytes. Strip padding and restore
// the source orientation for a preview at the detector's actual sample density.
extern "C" int pi_model_preview(void* h,const float* tensor,uint8_t* rgb){
    if(!h||!tensor||!rgb)return -1;const auto& p=*static_cast<const Plan*>(h);size_t plane=size_t(p.ow)*p.oh;
    int width=(p.rot==90||p.rot==270)?p.nh:p.nw;
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int y=0;y<p.nh;y++){
        const float* src=tensor+size_t(y+p.top)*p.ow+p.left;
        int start=p.rot==0?y*width:p.rot==90?(p.nw-1)*width+y:p.rot==180?(p.nh-1-y)*width+p.nw-1:p.nh-1-y;
        int step=p.rot==0?1:p.rot==90?-width:p.rot==180?-1:width;
        for(int x=0;x<p.nw;){
            size_t n=__riscv_vsetvl_e32m2(p.nw-x);
            for(int c=0;c<3;c++){
                auto u=__riscv_vle32_v_f32m2(src+c*plane+x,n);
                auto q=__riscv_vfcvt_rtz_xu_f_v_u32m2(__riscv_vfadd_vf_f32m2(__riscv_vfmul_vf_f32m2(u,255.f,n),.5f,n),n);
                auto b=__riscv_vnsrl_wx_u8mf2(__riscv_vnsrl_wx_u16m1(q,0,n),0,n);
                __riscv_vsse8_v_u8mf2(rgb+3ll*(start+x*step)+c,3*ptrdiff_t(step),b,n);
            }x+=int(n);
        }
    }
    return 0;
}
extern "C" int pi_apply(void* h,const void* input,float* out,int wide,int how){
    auto& p=*static_cast<Plan*>(h);
    if(bool(wide)!=(p.palette.size()>256))return -1;
    try{
        if(how<0||how>2)return -1;
        auto run=[&](auto v){auto read=[&](int i){return p.palette[v[i]];};
            if(how==0)eager(p,v,out);else if(how==1)fused(p,read,out);else separable(p,read,out);};
        if(wide)run(static_cast<const uint16_t*>(input));else run(static_cast<const uint8_t*>(input));
        return 0;
    }catch(...){return -1;}
}
extern "C" void pi_rgb(void* h,const uint8_t* rgb,float* out){
    const auto& p=*static_cast<const Plan*>(h);
    fused(p,[&](int i){const uint8_t* v=rgb+size_t(i)*3;return uint32_t(v[0])|(uint32_t(v[1])<<8)|(uint32_t(v[2])<<16);},out);
}
extern "C" int pi_yuv420(void* h,const uint8_t* planes,const uint8_t* rt,const uint8_t* bt,const uint16_t* ui,const uint8_t* gt,float* out){
    if(!h||!planes||!rt||!bt||!ui||!gt||!out)return -1;
    const auto& p=*static_cast<const Plan*>(h);if(p.chroma_x.empty()||p.chroma_y.empty())return -1;
    size_t n=size_t(p.h)*p.w,plane=size_t(p.ow)*p.oh;auto u=planes+n,v=u+n/4;
    auto color=[&](int yi,int uv){
        unsigned y=planes[yi],a=u[uv],b=v[uv],g=ui[(a<<8)|b];
        return unsigned(rt[(b<<8)|y])|(unsigned(gt[(g<<8)|y])<<8)|(unsigned(bt[(a<<8)|y])<<16);
    };
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int yy=0;yy<p.nh;yy++){
        float* dst=out+size_t(yy+p.top)*p.ow+p.left;auto y=p.ys[yy],cy=p.chroma_y[yy];
        for(int i=0;i<p.nw;i++){
            auto x=p.xs[i],cx=p.chroma_x[i];auto a=color(y.p+x.p,cy.p+cx.p),b=color(y.p+x.q,cy.p+cx.q);
            auto c=color(y.q+x.p,cy.q+cx.p),d=color(y.q+x.q,cy.q+cx.q);
            for(int k=0;k<3;k++){dst[k*plane+i]=p.norm[mix(a&255,b&255,c&255,d&255,x,y)];a>>=8;b>>=8;c>>=8;d>>=8;}
        }
    }
    return 0;
}
extern "C" int pi_yuv420_display(int h,int w,int nt,const uint8_t* planes,const uint8_t* rt,const uint8_t* bt,const uint16_t* ui,const uint8_t* gt,uint8_t* out){
    if(h<2||w<2||h%2||w%2||nt<1||nt>64||size_t(h)*w>INT32_MAX||!planes||!out)return -1;
    size_t n=size_t(h)*w;auto u=planes+n,v=u+n/4;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int row=0;row<h/2;row++){
        for(int col=0;col<w/2;col++){
            size_t pos=size_t(row)*(w/2)+col;unsigned a=u[pos],b=v[pos];auto r=rt+(b<<8),g=gt+(unsigned(ui[(a<<8)|b])<<8),bl=bt+(a<<8);
            for(int dy=0;dy<2;dy++){size_t pixel=size_t(2*row+dy)*w+2*col;for(int dx=0;dx<2;dx++,pixel++){unsigned y=planes[pixel];out[3*pixel]=r[y];out[3*pixel+1]=g[y];out[3*pixel+2]=bl[y];}}
        }
    }
    return 0;
}
extern "C" void pi_cv_threads(int nt){cv::setNumThreads(nt);}
extern "C" void pi_geometry(void* h,int32_t* meta,int32_t* xs,int32_t* ys){
    const auto& p=*static_cast<Plan*>(h);int32_t a[]={p.nw,p.nh,p.left,p.top,p.ow,p.oh};std::copy_n(a,6,meta);
    if(xs)for(auto v:p.xs){*xs++=v.p;*xs++=v.q;*xs++=v.a;*xs++=v.b;}
    if(ys)for(auto v:p.ys){*ys++=v.p;*ys++=v.q;*ys++=v.a;*ys++=v.b;}
}
extern "C" void pi_rgb_separable(void* h,const uint8_t* rgb,float* out){
    auto& p=*static_cast<Plan*>(h);
    separable(p,[&](int i){auto v=rgb+size_t(i)*3;return uint32_t(v[0])|(uint32_t(v[1])<<8)|(uint32_t(v[2])<<16);},out);
}
extern "C" int pi_display8(const uint8_t* gray,int n,const uint8_t* palette,uint8_t* rgb,int nt){
    if(!gray||!rgb||!palette||n<1||nt<1||nt>64)return -1;
    uint8_t lut[3][256];for(int i=0;i<256;i++)for(int c=0;c<3;c++)lut[c][i]=palette[3*i+c];
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int blk=0;blk<(n-1)/1024+1;blk++){
        int stop=std::min<int64_t>(n,(int64_t(blk)+1)*1024);
        for(int i=blk*1024;i<stop;){
            size_t vl=__riscv_vsetvl_e8m1(stop-i);auto g=__riscv_vle8_v_u8m1(gray+i,vl);
            for(int c=0;c<3;c++)__riscv_vsse8_v_u8m1(rgb+3ull*i+c,3,__riscv_vluxei8_v_u8m1(lut[c],g,vl),vl);
            i+=int(vl);
        }
    }
    return 0;
}
namespace {
struct Footprint{
    Plan* p;int active;
    std::vector<std::array<uint32_t,4>> neighbors;
    std::vector<int32_t> selected;
    struct Span{int begin,end;bool constant;};
    std::vector<Span> spans;std::vector<int> rows;std::vector<uint32_t> wa,wb;
};
}
// Compose the source fan geometry and the detector resize ONCE. The model still
// interpolates four *colors*, with the original integer rounding. Outside the
// actual radar support the source gray is zero, including white-zero palettes.
extern "C" void* pi_fan_create(void* prep,const int32_t* screen,int active,int* nselected){
    if(!prep||!screen||active<1||!nselected)return nullptr;
    try{auto f=std::make_unique<Footprint>();auto& p=*static_cast<Plan*>(prep);f->p=&p;f->active=active;
        if(p.palette.size()!=256)return nullptr;
        std::vector<int32_t> grid(size_t(p.h)*p.w,-1),ids(active+1,-1);
        for(int a=0;a<active;a++){int i=screen[a];if(i<0||size_t(i)>=grid.size()||grid[i]!=-1)return nullptr;grid[i]=a;}
        f->neighbors.reserve(size_t(p.nh)*p.nw);
        for(auto y:p.ys)for(auto x:p.xs){
            std::array<uint32_t,4> ns{};int i=0;
            for(int src:{y.p+x.p,y.p+x.q,y.q+x.p,y.q+x.q}){auto j=grid[src];ns[i++]=j<0?active:j;if(j>=0)ids[j]=0;}
            f->neighbors.push_back(ns);
        }
        for(int i=0;i<active;i++)if(ids[i]==0){ids[i]=int(f->selected.size());f->selected.push_back(i);}
        ids[active]=int(f->selected.size());
        for(auto& ns:f->neighbors)for(auto& j:ns)j=uint32_t(ids[j]);
        for(auto x:p.xs){f->wa.push_back(x.a);f->wb.push_back(x.b);}
        auto blank=[&](size_t j){for(auto id:f->neighbors[j])if(id!=f->selected.size())return false;return true;};
        for(int y=0;y<p.nh;y++){
            size_t row=size_t(y)*p.nw;f->rows.push_back(int(f->spans.size()));
            for(int x=0;x<p.nw;){int begin=x;bool bg=blank(row+x++);while(x<p.nw&&bg==blank(row+x))x++;f->spans.push_back({begin,x,bg});}
        }
        f->rows.push_back(int(f->spans.size()));
        *nselected=int(f->selected.size());return f.release();
    }catch(...){return nullptr;}
}
extern "C" void pi_fan_free(void* h){delete static_cast<Footprint*>(h);}
extern "C" void pi_fan_indices(void* h,int32_t* out){
    const auto& f=*static_cast<Footprint*>(h);std::copy(f.selected.begin(),f.selected.end(),out);
}
extern "C" uint64_t pi_fan_seed(void* h,float* out){
    const auto& f=*static_cast<const Footprint*>(h);const auto& p=*f.p;const auto bg=p.palette[0];size_t plane=size_t(p.ow)*p.oh;
    std::fill_n(out,3*plane,p.norm[114]);uint64_t count=0;
    for(int yy=0;yy<p.nh;yy++){auto dst=out+size_t(yy+p.top)*p.ow+p.left;
        for(int s=f.rows[yy];s<f.rows[yy+1];s++){auto sp=f.spans[s];if(!sp.constant)continue;
            for(int c=0;c<3;c++)std::fill(dst+c*plane+sp.begin,dst+c*plane+sp.end,p.norm[(bg>>(8*c))&255]);count+=sp.end-sp.begin;}
    }
    return count;
}
extern "C" void pi_fan_apply(void* h,const uint8_t* selected,float* out){
    const auto& f=*static_cast<Footprint*>(h);const auto& p=*f.p;size_t plane=size_t(p.ow)*p.oh;
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int yy=0;yy<p.nh;yy++){
        float* dst=out+size_t(yy+p.top)*p.ow+p.left;const auto& y=p.ys[yy];auto row=f.neighbors.data()+size_t(yy)*p.nw;
        for(int i=0;i<p.nw;i++){const auto& n=row[i];auto a=p.palette[selected[n[0]]],b=p.palette[selected[n[1]]],c=p.palette[selected[n[2]]],d=p.palette[selected[n[3]]];
            for(int ch=0;ch<3;ch++){dst[ch*plane+i]=p.norm[mix(a&255,b&255,c&255,d&255,p.xs[i],y)];a>>=8;b>>=8;c>>=8;d>>=8;}
        }
    }
}
// Same byte rounding as pi_fan_apply. Only a source footprint that is entirely
// outside the radar grid can be filled with the constant zero-index color.
// Modes 0 and 1 assign every content element. Mode 2 requires an exclusively
// owned tensor initialized by pi_fan_seed, and the same immutable zero-index background.
extern "C" void pi_fan_runs(void* h,const uint8_t* selected,float* out,int use_rvv){
    const auto& f=*static_cast<const Footprint*>(h);const auto& p=*f.p;size_t plane=size_t(p.ow)*p.oh;
    uint32_t bg=p.palette[selected[f.selected.size()]];
    #pragma omp parallel for num_threads(p.nt) schedule(static)
    for(int yy=0;yy<p.nh;yy++){
        float* dst=out+size_t(yy+p.top)*p.ow+p.left;const auto& y=p.ys[yy];auto row=f.neighbors.data()+size_t(yy)*p.nw;
        for(int j=f.rows[yy];j<f.rows[yy+1];j++){
            auto sp=f.spans[j];
            if(sp.constant){if(use_rvv!=2||selected[f.selected.size()]!=0)for(int c=0;c<3;c++)std::fill(dst+c*plane+sp.begin,dst+c*plane+sp.end,p.norm[(bg>>(8*c))&255]);continue;}
            for(int i=sp.begin;i<sp.end;){
                if(!use_rvv || sp.end-i<4){
                    const auto& n=row[i];auto a=p.palette[selected[n[0]]],b=p.palette[selected[n[1]]],c=p.palette[selected[n[2]]],d=p.palette[selected[n[3]]];
                    for(int ch=0;ch<3;ch++){dst[ch*plane+i]=p.norm[mix(a&255,b&255,c&255,d&255,p.xs[i],y)];a>>=8;b>>=8;c>>=8;d>>=8;}
                    i++;continue;
                }
                size_t n=__riscv_vsetvl_e32m2(sp.end-i);
                auto ids=__riscv_vlseg4e32_v_u32m2x4(row[i].data(),n);
                auto color=[&](vuint32m2_t ix){
                    auto g=__riscv_vluxei32_v_u8mf2(selected,ix,n);
                    return __riscv_vluxei32_v_u32m2(p.palette.data(),__riscv_vsll_vx_u32m2(__riscv_vzext_vf4_u32m2(g,n),2,n),n);
                };
                auto a=color(__riscv_vget_v_u32m2x4_u32m2(ids,0)),b=color(__riscv_vget_v_u32m2x4_u32m2(ids,1));
                auto c=color(__riscv_vget_v_u32m2x4_u32m2(ids,2)),d=color(__riscv_vget_v_u32m2x4_u32m2(ids,3));
                auto wa=__riscv_vle32_v_u32m2(f.wa.data()+i,n),wb=__riscv_vle32_v_u32m2(f.wb.data()+i,n);
                auto horizontal=[&](vuint32m2_t l,vuint32m2_t r){
                    auto t=__riscv_vmul_vv_u32m2(__riscv_vand_vx_u32m2(l,255,n),wa,n);
                    return __riscv_vsrl_vx_u32m2(__riscv_vmacc_vv_u32m2(t,__riscv_vand_vx_u32m2(r,255,n),wb,n),4,n);
                };
                for(int ch=0;ch<3;ch++){
                    auto u=__riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(horizontal(a,b),y.a,n),16,n);
                    auto v=__riscv_vsrl_vx_u32m2(__riscv_vmul_vx_u32m2(horizontal(c,d),y.b,n),16,n);
                    auto z=__riscv_vsrl_vx_u32m2(__riscv_vadd_vx_u32m2(__riscv_vadd_vv_u32m2(u,v,n),2,n),2,n);
                    __riscv_vse32_v_f32m2(dst+ch*plane+i,__riscv_vluxei32_v_f32m2(p.norm.data(),__riscv_vsll_vx_u32m2(z,2,n),n),n);
                    a=__riscv_vsrl_vx_u32m2(a,8,n);b=__riscv_vsrl_vx_u32m2(b,8,n);c=__riscv_vsrl_vx_u32m2(c,8,n);d=__riscv_vsrl_vx_u32m2(d,8,n);
                }
                i+=int(n);
            }
        }
    }
}
namespace {
struct Tile{int x0,y0,x1,y1,sx0,sy0,sx1,sy1;};
struct Delta{Plan* p;int bytes;bool initialized=false;std::vector<Tile> tiles;std::vector<uint8_t> prev;};
}
extern "C" void* pi_delta_create(void* h,int kind,int tw,int th){
    if(!h||kind<0||kind>2||tw<4||th<4||tw>256||th>256)return nullptr;
    try{
        auto d=std::make_unique<Delta>();auto& p=*static_cast<Plan*>(h);d->p=&p;d->bytes=kind==1?3:kind==2?2:1;
        if(kind!=1 && (p.palette.size()>256)!=(kind==2))return nullptr;
        d->prev.resize(size_t(p.h)*p.w*d->bytes);
        for(int y0=0;y0<p.nh;y0+=th)for(int x0=0;x0<p.nw;x0+=tw){
            int x1=std::min(p.nw,x0+tw),y1=std::min(p.nh,y0+th);Tile t{x0,y0,x1,y1,p.w,p.h,-1,-1};
            int xl=INT32_MAX,xh=0,yl=INT32_MAX,yh=0;
            for(int x=x0;x<x1;x++){auto q=p.xs[x];xl=std::min({xl,q.p,q.q});xh=std::max({xh,q.p,q.q});}
            for(int y=y0;y<y1;y++){auto q=p.ys[y];yl=std::min({yl,q.p,q.q});yh=std::max({yh,q.p,q.q});}
            for(int xx:{xl,xh})for(int yy:{yl,yh}){int i=xx+yy,x=i%p.w,y=i/p.w;t.sx0=std::min(t.sx0,x);t.sx1=std::max(t.sx1,x);t.sy0=std::min(t.sy0,y);t.sy1=std::max(t.sy1,y);}
            d->tiles.push_back(t);
        }
        return d.release();
    }catch(...){return nullptr;}
}
extern "C" void pi_delta_free(void* h){delete static_cast<Delta*>(h);}
extern "C" void pi_delta_reset(void* h){static_cast<Delta*>(h)->initialized=false;}
extern "C" int pi_delta_apply(void* h,const uint8_t* input,float* out,int64_t* stats){
    auto& d=*static_cast<Delta*>(h);auto& p=*d.p;int64_t unchanged=0,pixels=0,bytes_compared=0;
    const size_t stride=size_t(p.w)*d.bytes,plane=size_t(p.ow)*p.oh;const bool warm=d.initialized;
    #pragma omp parallel for schedule(static) num_threads(p.nt) reduction(+:unchanged,pixels,bytes_compared)
    for(size_t j=0;j<d.tiles.size();j++){
        auto t=d.tiles[j];bool same=warm;size_t bytes=size_t(t.sx1-t.sx0+1)*d.bytes;
        if(warm)for(int r=t.sy0;r<=t.sy1;r++){
            size_t i=size_t(r)*stride+size_t(t.sx0)*d.bytes;bytes_compared+=bytes;
            if(std::memcmp(input+i,d.prev.data()+i,bytes)!=0){same=false;break;}
        }
        if(same){unchanged++;pixels+=int64_t(t.x1-t.x0)*(t.y1-t.y0);continue;}
        auto read=[&](int i)->uint32_t{
            if(d.bytes==1)return p.palette[input[i]];
            if(d.bytes==2)return p.palette[reinterpret_cast<const uint16_t*>(input)[i]];
            auto v=input+3ull*i;return uint32_t(v[0])|(uint32_t(v[1])<<8)|(uint32_t(v[2])<<16);
        };
        for(int yy=t.y0;yy<t.y1;yy++){
            const auto& y=p.ys[yy];auto dst=out+size_t(yy+p.top)*p.ow+p.left;
            for(int i=t.x0;i<t.x1;i++){
                const auto& x=p.xs[i];auto a=read(y.p+x.p),b=read(y.p+x.q),c=read(y.q+x.p),e=read(y.q+x.q);
                for(int ch=0;ch<3;ch++){dst[ch*plane+i]=p.norm[mix(a&255,b&255,c&255,e&255,x,y)];a>>=8;b>>=8;c>>=8;e>>=8;}
            }
        }
    }
    // Only after ALL old-vs-current comparisons finish. The caller may immediately overwrite its source.
    std::memcpy(d.prev.data(),input,d.prev.size());d.initialized=true;
    stats[0]=unchanged;stats[1]=int64_t(d.tiles.size());stats[2]=pixels;stats[3]=int64_t(p.nw)*p.nh;stats[4]=bytes_compared;return 0;
}
