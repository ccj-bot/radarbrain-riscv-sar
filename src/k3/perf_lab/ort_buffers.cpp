// Optional direct ONNX Runtime C/C++ API path using the installed SpacemiT provider.
// The model and CPU-owned NumPy buffers remain local; the source data does not change.
#include <onnxruntime_cxx_api.h>
#include <spacemit_ort_env_c_api.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
void message(char* dst,size_t n,const char* x){if(dst&&n)std::snprintf(dst,n,"%s",x);}
struct Net{
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"k3-buffer"};
    Ort::SessionOptions opts;Ort::Session session{nullptr};Ort::RunOptions run;Ort::MemoryInfo cpu=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    std::string in,out;std::vector<int64_t> is,os;size_t ni=1,no=1;
    Net(const char* path,int nt,const char* profile,bool arena){
        if(nt<1||nt>8)throw std::runtime_error("invalid thread count");
        opts.SetIntraOpNumThreads(nt);opts.SetInterOpNumThreads(1);opts.SetLogSeverityLevel(3);
        opts.AddConfigEntry("session.intra_op.allow_spinning","0");opts.AddConfigEntry("session.inter_op.allow_spinning","0");
        if(!arena){opts.DisableCpuMemArena();opts.DisableMemPattern();}
        if(profile&&*profile)opts.EnableProfiling(profile);
        auto th=std::to_string(nt);const char* keys[]={"SPACEMIT_EP_INTRA_THREAD_NUM","SPACEMIT_EP_INTER_THREAD_NUM"};const char* vals[]={th.c_str(),"1"};
        Ort::ThrowOnError(OrtSessionOptionsSpaceMITEnvInit(opts,keys,vals,2));session=Ort::Session(env,path,opts);
        if(session.GetInputCount()!=1||session.GetOutputCount()!=1)throw std::runtime_error("one static detector input and output required");
        Ort::AllocatorWithDefaultOptions allocator;in=session.GetInputNameAllocated(0,allocator).get();out=session.GetOutputNameAllocated(0,allocator).get();
        auto inf=session.GetInputTypeInfo(0),ouf=session.GetOutputTypeInfo(0);auto it=inf.GetTensorTypeAndShapeInfo(),ot=ouf.GetTensorTypeAndShapeInfo();
        is=it.GetShape();os=ot.GetShape();
        if(it.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||ot.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT||
           is.size()!=4||is[0]!=1||is[1]!=3||is[2]<1||is[2]>640||is[3]<1||is[3]>640||os.size()!=3||os[0]!=1||os[1]!=13||os[2]<1||os[2]>8400)throw std::runtime_error("unsupported model I/O contract");
        for(auto s:is)ni*=size_t(s);for(auto s:os)no*=size_t(s);
    }
};
struct Buffers{
    Net& net;Ort::Value x,y;Ort::IoBinding binding{nullptr};
    Buffers(Net& n,float* input,float* out,bool bind):net(n),
        x(Ort::Value::CreateTensor<float>(n.cpu,input,n.ni,n.is.data(),n.is.size())),y(Ort::Value::CreateTensor<float>(n.cpu,out,n.no,n.os.data(),n.os.size())){
        if(bind){binding=Ort::IoBinding(n.session);binding.BindInput(n.in.c_str(),x);binding.BindOutput(n.out.c_str(),y);}
    }
    void eval(){
        if(binding){net.session.Run(net.run,binding);binding.SynchronizeOutputs();}
        else{const char* ins=net.in.c_str();const char* outs=net.out.c_str();net.session.Run(net.run,&ins,&x,1,&outs,&y,1);}
    }
};
}
extern "C" void* k3ort_new(const char* path,int threads,const char* profile,int arena,int32_t* shapes,char* error,size_t n){
    try{
        auto v=std::make_unique<Net>(path,threads,profile,arena!=0);int i=0;for(auto s:v->is)shapes[i++]=int32_t(s);for(auto s:v->os)shapes[i++]=int32_t(s);return v.release();
    }catch(const std::exception& e){message(error,n,e.what());return nullptr;}
}
extern "C" void k3ort_free(void* p){delete static_cast<Net*>(p);}
extern "C" void* k3ort_buffers(void* net,float* in,float* out,int bind,char* error,size_t n){
    try{return new Buffers(*static_cast<Net*>(net),in,out,bind!=0);}catch(const std::exception& e){message(error,n,e.what());return nullptr;}
}
extern "C" void k3ort_drop_buffers(void* ptr){delete static_cast<Buffers*>(ptr);}
extern "C" int k3ort_eval(void* b,int count,char* error,size_t n){
    if(!b||count<1)return -1;
    try{for(int i=0;i<count;i++)static_cast<Buffers*>(b)->eval();return 0;}catch(const std::exception& e){message(error,n,e.what());return -1;}
}
extern "C" int k3ort_end_profile(void* p,char* file,size_t n){
    try{Ort::AllocatorWithDefaultOptions a;auto name=static_cast<Net*>(p)->session.EndProfilingAllocated(a);message(file,n,name.get());return 0;}
    catch(const std::exception& e){message(file,n,e.what());return -1;}
}
