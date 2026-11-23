// Optional path for 24-bit uncompressed Windows BMP and exact byte/255 conversion.
#pragma once
#include <algorithm>
#include <array>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <riscv_vector.h>

struct MappedBmp {
    void* data=MAP_FAILED;
    size_t bytes=0;
    ~MappedBmp(){if(data!=MAP_FAILED)munmap(data,bytes);}
    bool rotated(const char* path,int rot,cv::Mat& image,int& width,int& height){
        int fd=open(path,O_RDONLY|O_CLOEXEC);if(fd<0)return false;
        struct stat st{};bool ok=fstat(fd,&st)==0&&S_ISREG(st.st_mode)&&st.st_size>=54;
        if(ok){bytes=size_t(st.st_size);data=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);}
        close(fd);if(data==MAP_FAILED)return false;
        auto b=static_cast<const uint8_t*>(data);
        auto u32=[&](int i){return uint32_t(b[i])|uint32_t(b[i+1])<<8|uint32_t(b[i+2])<<16|uint32_t(b[i+3])<<24;};
        if(b[0]!='B'||b[1]!='M'||u32(14)<40||b[26]!=1||b[27]||b[28]!=24||b[29]||u32(30))return false;
        int w=int32_t(u32(18)),h=int32_t(u32(22));
        if(w<=0||w>32768||h==0||h < -32768 ||h>32768)return false;
        size_t stride=(size_t(w)*3+3)&~size_t(3);int rows=std::abs(h);size_t off=u32(10);
        if(off<54||off>bytes||stride*rows>bytes-off)return false;
        width=w;height=rows;
        cv::Mat view(rows,w,CV_8UC3,const_cast<uint8_t*>(b+off),stride);
        if(h>0){
            if(rot==90)cv::transpose(view,image);
            else if(rot==270){cv::Mat t;cv::transpose(view,t);cv::flip(t,image,-1);}
            else cv::flip(view,image,rot==180?1:0);
        }else if(rot==90)cv::rotate(view,image,cv::ROTATE_90_CLOCKWISE);
        else if(rot==270)cv::rotate(view,image,cv::ROTATE_90_COUNTERCLOCKWISE);
        else if(rot==180)cv::rotate(view,image,cv::ROTATE_180);
        else image=view;
        return true;
    }
};
static inline void perf_pack(const cv::Mat& in,bool bgr,int size,int left,int top,float* out){
    constexpr float pad=114.f/255.f;
    static const std::array<float,256> table=[](){
        std::array<float,256> a{};for(int i=0;i<256;i++)a[i]=float(i)/255.f;return a;
    }();
    size_t plane=size_t(size)*size;
    for(int c=0;c<3;c++){
        float* dst=out+c*plane;std::fill_n(dst,top*size,pad);
        std::fill(dst+(top+in.rows)*size,dst+plane,pad);
    }
    for(int y=0;y<in.rows;y++){
        const uint8_t* src=in.ptr<uint8_t>(y);
        float* dst=out+(top+y)*size;
        for(int c=0;c<3;c++){auto d=dst+c*plane;std::fill_n(d,left,pad);std::fill(d+left+in.cols,d+size,pad);}
        for(int x=0;x<in.cols;){
            size_t n=__riscv_vsetvl_e8m1(in.cols-x);
            auto rgb=__riscv_vlseg3e8_v_u8m1x3(src+3*x,n);
            auto convert=[&](vuint8m1_t v){
                auto ix=__riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(v,n),2,n);
                return __riscv_vluxei16_v_f32m4(table.data(),ix,n);
            };
            float* d=dst+left+x;
            __riscv_vse32_v_f32m4(d+(bgr?2*plane:0),convert(__riscv_vget_v_u8m1x3_u8m1(rgb,0)),n);
            __riscv_vse32_v_f32m4(d+plane,convert(__riscv_vget_v_u8m1x3_u8m1(rgb,1)),n);
            __riscv_vse32_v_f32m4(d+(bgr?0:2*plane),convert(__riscv_vget_v_u8m1x3_u8m1(rgb,2)),n);
            x+=int(n);
        }
    }
}
#ifdef K3_PERF_PIXEL_I8
static inline void perf_pack(const cv::Mat& in,bool bgr,int size,int left,int top,int8_t* out){
    size_t plane=size_t(size)*size;
    // XOR the sign bit: uint8 v becomes signed int8 (v-128) without a float buffer.
    auto plane0=reinterpret_cast<uint8_t*>(out);
    for(int c=0;c<3;c++){
        auto d=plane0+c*plane;std::fill_n(d,top*size,114^128);
        std::fill(d+(top+in.rows)*size,d+plane,114^128);
    }
    for(int y=0;y<in.rows;y++){
        auto src=in.ptr<uint8_t>(y);
        auto row=plane0+(top+y)*size;
        for(int c=0;c<3;c++){auto d=row+c*plane;std::fill_n(d,left,114^128);std::fill(d+left+in.cols,d+size,114^128);}
        for(int x=0;x<in.cols;){
            size_t n=__riscv_vsetvl_e8m1(in.cols-x);
            auto rgb=__riscv_vlseg3e8_v_u8m1x3(src+3*x,n);auto d=row+left+x;
            __riscv_vse8_v_u8m1(d+(bgr?2*plane:0),__riscv_vxor_vx_u8m1(__riscv_vget_v_u8m1x3_u8m1(rgb,0),128,n),n);
            __riscv_vse8_v_u8m1(d+plane,__riscv_vxor_vx_u8m1(__riscv_vget_v_u8m1x3_u8m1(rgb,1),128,n),n);
            __riscv_vse8_v_u8m1(d+(bgr?0:2*plane),__riscv_vxor_vx_u8m1(__riscv_vget_v_u8m1x3_u8m1(rgb,2),128,n),n);
            x+=int(n);
        }
    }
}
#endif
