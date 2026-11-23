// Optional timing oracle. Link against the user's unmodified NX CPU math/render
// sources; neither the acquisition stack nor the detector is linked. All arrays
// crossing this ABI explicitly specify their orientation.
#include "fft_imaging/core_pipeline.hpp"
#include "fft_imaging/range_angle_imager.hpp"
#include "fft_imaging/image_writer.hpp"
#include <opencv2/core.hpp>
#include <algorithm>
#include <cstring>
#include <memory>
#include <omp.h>
namespace fi=fft_imaging;
namespace {
using Complex=fi::Complex;
struct Ref {
    fi::CorePipeline core; fi::RangeAngleRemapPlan plan; fi::RemapBuffers buf;
    fi::FrameSelection select; fi::RenderConfig render; int na,nr,nt;
    Ref(int rows,int cols,double speed,double prf,double spacing,int n):
        core(fi::ImagingConfig{size_t(cols),{}},fi::PipelineConfig{fi::PipelineMode::Runtime}),na(rows),nr(cols),nt(n) {
        fi::SceneGridConfig cfg;cfg.prf_hz=prf;cfg.grid_spacing_m=spacing;
        plan=fi::build_range_angle_remap_plan(nr,na,cfg,speed);
        fi::resize_remap_buffers(plan,buf);
        select.frag=na;select.step=na;select.zero_range_bins=100;select.circshift_range_bins=nr/2;
        select.zero_head_after_shift=20;select.zero_tail_after_shift=20;render.jet_levels=15000;
    }
};
}
#define ORACLE extern "C" __attribute__((visibility("default")))
ORACLE void* nx_ref_create(int na,int nr,double velocity,double prf,double spacing,int threads,int* shape){
    if(!shape||na<4||nr<128||velocity<=0||prf<=0||spacing<=0||threads<1)return nullptr;
    try{auto p=std::make_unique<Ref>(na,nr,velocity,prf,spacing,threads);
        shape[0]=int(p->plan.geometry.ay_m.size());shape[1]=int(p->plan.geometry.ax_m.size());return p.release();}
    catch(...){return nullptr;}
}
ORACLE void nx_ref_free(void* h){delete static_cast<Ref*>(h);}
ORACLE int nx_ref_fft(void* h,const Complex* echo,Complex* spec){
    try{auto& p=*static_cast<Ref*>(h);
        // Row-major [chirp,range] matches Eigen column-major [range,chirp].
        auto a=p.core.run_fft_instant_imaging_frame(Eigen::Map<const fi::MatrixXc>(echo,p.nr,p.na),p.select);
        std::copy_n(a.fft2_after_azimuth_fft.data(),size_t(p.nr)*p.na,spec);return 0;
    }catch(...){return -1;}
}
ORACLE int nx_ref_remap(void* h,const Complex* spec,int spline,Complex* out){
    try{auto& p=*static_cast<Ref*>(h);omp_set_num_threads(p.nt);
        fi::remap_fft_to_range_angle(Eigen::Map<const fi::MatrixXc>(spec,p.nr,p.na),p.plan,
            spline?fi::InterpolationMode::Spline:fi::InterpolationMode::Bilinear,p.buf,true);
        auto &z=p.buf.remapped_fliplr_image;
        // Copy through the C API in native Eigen order; the benchmark preallocates Fortran-order output.
        std::copy_n(z.data(),z.size(),out);return 0;
    }catch(...){return -1;}
}
ORACLE int nx_ref_color(void* h,const Complex* img,int levels,int white,uint8_t* rgb){
    try{auto& p=*static_cast<Ref*>(h);omp_set_num_threads(p.nt);
        auto &z=p.buf.remapped_fliplr_image;p.render.jet_levels=levels;p.render.low_value_white=white;
        auto bgr=fi::render_complex_image_to_bgr(Eigen::Map<const fi::MatrixXc>(img,z.rows(),z.cols()),p.render);
        for(int y=0;y<bgr.rows;y++){auto r=bgr.ptr<uint8_t>(y);auto d=rgb+size_t(y)*bgr.cols*3;
            for(int x=0;x<bgr.cols;x++){d[3*x]=r[3*x+2];d[3*x+1]=r[3*x+1];d[3*x+2]=r[3*x];}}
        return 0;
    }catch(...){return -1;}
}
