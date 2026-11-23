// Lane-zero RD preview: same two Hann windows and signed fftshift as raw_rd_replay.py.
#include <fftw3.h>
#include <omp.h>
#include <cstdint>
#include <cstring>
#include <new>
#include <algorithm>
struct RD{
    int m,n,t; fftwf_complex *input=nullptr,*output=nullptr; fftwf_plan p=nullptr;
    ~RD(){if(p)fftwf_destroy_plan(p);fftwf_free(input);fftwf_free(output);}
};
extern "C" void* rd_create(int m,int n,int threads){
    if(m<2||n<2||m%2||n%2||threads<1)return nullptr;
    auto d=new(std::nothrow) RD{m,n,threads};if(!d)return nullptr;
    d->input=fftwf_alloc_complex(size_t(m)*n);d->output=fftwf_alloc_complex(size_t(m)*n);
    if(!d->input||!d->output||!fftwf_init_threads()){delete d;return nullptr;}
    fftwf_plan_with_nthreads(threads);
    d->p=fftwf_plan_dft_2d(m,n,d->input,d->output,FFTW_FORWARD,FFTW_MEASURE);
    if(!d->p){delete d;return nullptr;}return d;
}
extern "C" void rd_destroy(void* p){delete static_cast<RD*>(p);}
extern "C" void rd_execute(void* handle,const int16_t* words,const float* wr,const float* wd,float* dst){
    auto& d=*static_cast<RD*>(handle);
    #pragma omp parallel for num_threads(d.t) schedule(static)
    for(int j=0;j<d.m;j++){
        auto in=d.input+size_t(j)*d.n;const auto raw=words+size_t(j)*d.n*8;
        for(int i=0;i<d.n;i++){
            in[i][0]=(float(raw[8*i])*wr[i])*wd[j];
            in[i][1]=(float(raw[8*i+4])*wr[i])*wd[j];
        }
    }
    fftwf_execute(d.p);
    #pragma omp parallel for num_threads(d.t) schedule(static)
    for(int j=0;j<d.m;j++){
        int jj=(j+d.m/2)%d.m;auto src=d.output+size_t(j)*d.n;
        auto row=dst+2*size_t(jj)*d.n;
        std::memcpy(row,src+d.n/2,d.n*sizeof(float));
        std::memcpy(row+d.n,src,d.n*sizeof(float));
    }
}
