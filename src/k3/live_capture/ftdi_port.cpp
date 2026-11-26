#include "ftd2xx.h"
#include <ftdi.h>
#include <libusb.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>

struct K3FtdiPort {
    ftdi_context* f=ftdi_new();
    int index=0;
    std::array<unsigned char,512> cache{};
    size_t pos=0,end=0;
    ~K3FtdiPort(){if(f)ftdi_free(f);}
};
namespace {
constexpr int vid=0x451,pid=0xfd03;
bool opened[4]{};
char product[64]{},serial[24]{};
FT_STATUS ok(int v){return v<0?1:0;}
// Queue queries in the TI code are immediately followed by a read. Retain the
// byte actually received; libftdi strips the FTDI modem-status prefix for us.
int fill(K3FtdiPort* p){
    auto f=p->f;
    if(p->pos<p->end)return int(p->end-p->pos);
    p->pos=p->end=0;
    int timeout=f->usb_read_timeout;f->usb_read_timeout=3;
    int n=ftdi_read_data(f,p->cache.data(),1);
    f->usb_read_timeout=timeout;
    if(n==LIBUSB_ERROR_TIMEOUT)return 0;
    if(n<0)return n;
    p->end=n;
    if(n && f->readbuffer_remaining){
        int rest=std::min<size_t>(f->readbuffer_remaining,p->cache.size()-n);
        int add=ftdi_read_data(f,p->cache.data()+n,rest);if(add<0)return add;
        p->end+=add;
    }
    return int(p->end);
}
}
FT_STATUS FT_SetVIDPID(unsigned v,unsigned p){return v!=vid || p!=pid;}
FT_STATUS FT_CreateDeviceInfoList(DWORD* n){
    auto f=ftdi_new();if(!f)return 1;
    ftdi_device_list* list=nullptr;int found=ftdi_usb_find_all(f,&list,vid,pid);
    *n=0;
    libusb_config_descriptor* cfg=nullptr;
    if(found==1 && libusb_get_active_config_descriptor(list->dev,&cfg)==0){
        // D2XX appends A..D to the actual USB product string. The TI port uses
        // those names to locate SPI and GPIO; don't invent a missing interface.
        if(cfg->bNumInterfaces==4 && ftdi_usb_get_strings2(f,list->dev,nullptr,0,
                product,sizeof(product),serial,sizeof(serial))==0)*n=4;
        libusb_free_config_descriptor(cfg);
    }
    ftdi_list_free(&list);ftdi_free(f);return *n==4?FT_OK:1;
}
FT_STATUS FT_GetDeviceInfoList(FT_DEVICE_LIST_INFO_NODE* nodes,DWORD* n){
    for(unsigned i=0;i<std::min<DWORD>(*n,4);i++){
        nodes[i]={};nodes[i].Flags=opened[i]?FT_FLAGS_OPENED:0;
        std::snprintf(nodes[i].Description,sizeof(nodes[i].Description),"%s %c",product,'A'+i);
        std::snprintf(nodes[i].SerialNumber,sizeof(nodes[i].SerialNumber),"%s%c",serial,'A'+i);
    }
    return FT_OK;
}
FT_STATUS FT_Open(int i,FT_HANDLE* out){
    if(i<0||i>3||opened[i])return 1;
    auto p=std::make_unique<K3FtdiPort>();auto f=p->f;
    if(!f)return 1;
    f->module_detach_mode=DONT_DETACH_SIO_MODULE;
    if(ftdi_set_interface(f,static_cast<ftdi_interface>(INTERFACE_A+i))<0||ftdi_usb_open(f,vid,pid)<0){
        std::fprintf(stderr,"FTDI %c open: %s\n",'A'+i,ftdi_get_error_string(f));return 1;}
    p->index=i;opened[i]=true;*out=p.release();return FT_OK;
}
FT_STATUS FT_Close(FT_HANDLE p){
    if(!p)return 1;
    int rc=ftdi_usb_close(p->f);opened[p->index]=false;delete p;return ok(rc);
}
FT_STATUS FT_GetQueueStatus(FT_HANDLE p,DWORD* n){
    int got=fill(p);*n=got>0?DWORD(got):0;return ok(got);
}
FT_STATUS FT_Read(FT_HANDLE p,void* out,DWORD n,DWORD* got){
    auto b=static_cast<unsigned char*>(out);*got=std::min<size_t>(n,p->end-p->pos);
    if(*got){std::memcpy(b,p->cache.data()+p->pos,*got);p->pos+=*got;}
    auto end=std::chrono::steady_clock::now()+std::chrono::milliseconds(p->f->usb_read_timeout);
    while(*got<n && std::chrono::steady_clock::now()<end){
        int x=ftdi_read_data(p->f,b+*got,n-*got);if(x<0)return 1;*got+=x;
    }
    return *got==n?FT_OK:1;
}
FT_STATUS FT_Write(FT_HANDLE p,const void* buf,DWORD n,DWORD* wrote){
    int rc=ftdi_write_data(p->f,static_cast<const unsigned char*>(buf),n);
    *wrote=rc>0?DWORD(rc):0;return rc==int(n)?FT_OK:1;
}
FT_STATUS FT_SetBitMode(FT_HANDLE p,BYTE mask,BYTE mode){return ok(ftdi_set_bitmode(p->f,mask,mode));}
FT_STATUS FT_GetBitMode(FT_HANDLE p,BYTE* pins){return ok(ftdi_read_pins(p->f,pins));}
FT_STATUS FT_SetTimeouts(FT_HANDLE p,DWORD r,DWORD w){p->f->usb_read_timeout=r;p->f->usb_write_timeout=w;return FT_OK;}
FT_STATUS FT_SetUSBParameters(FT_HANDLE p,DWORD r,DWORD w){
    return ok(ftdi_read_data_set_chunksize(p->f,r))||ok(ftdi_write_data_set_chunksize(p->f,w));}
FT_STATUS FT_SetLatencyTimer(FT_HANDLE p,BYTE ms){return ok(ftdi_set_latency_timer(p->f,ms));}
FT_STATUS FT_SetChars(FT_HANDLE p,BYTE ev,BYTE en,BYTE er,BYTE ee){
    return ok(ftdi_set_event_char(p->f,ev,en))||ok(ftdi_set_error_char(p->f,er,ee));}
FT_STATUS FT_SetBaudRate(FT_HANDLE p,DWORD r){return ok(ftdi_set_baudrate(p->f,r));}
FT_STATUS FT_ResetPort(FT_HANDLE p){return ok(ftdi_usb_reset(p->f));}
