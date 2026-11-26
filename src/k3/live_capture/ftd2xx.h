// Private source adapter for the TI DevPack calls used by mmwl_port_ftdi.cpp.
// Not a drop-in D2XX binary library.
#pragma once
#include <cstdint>
using DWORD = uint32_t;
using LPDWORD = DWORD*;
using BYTE = unsigned char;
using BOOLEAN = unsigned char;
using LPVOID = void*;
using FT_HANDLE = struct K3FtdiPort*;
using FT_STATUS = int;
#define WINAPI
#define TRUE 1
#define FALSE 0
enum {FT_OK=0,FT_FLAGS_OPENED=1,FT_BITMODE_RESET=0,FT_BITMODE_ASYNC_BITBANG=1,FT_BITMODE_MPSSE=2};
struct FT_DEVICE_LIST_INFO_NODE {DWORD Flags; char SerialNumber[32],Description[96];};
FT_STATUS FT_SetVIDPID(unsigned,unsigned);
FT_STATUS FT_CreateDeviceInfoList(DWORD*);
FT_STATUS FT_GetDeviceInfoList(FT_DEVICE_LIST_INFO_NODE*,DWORD*);
FT_STATUS FT_Open(int,FT_HANDLE*);
FT_STATUS FT_Close(FT_HANDLE);
FT_STATUS FT_GetQueueStatus(FT_HANDLE,DWORD*);
FT_STATUS FT_Read(FT_HANDLE,void*,DWORD,DWORD*);
FT_STATUS FT_Write(FT_HANDLE,const void*,DWORD,DWORD*);
FT_STATUS FT_SetBitMode(FT_HANDLE,BYTE,BYTE);
FT_STATUS FT_GetBitMode(FT_HANDLE,BYTE*);
FT_STATUS FT_SetTimeouts(FT_HANDLE,DWORD,DWORD);
FT_STATUS FT_SetUSBParameters(FT_HANDLE,DWORD,DWORD);
FT_STATUS FT_SetLatencyTimer(FT_HANDLE,BYTE);
FT_STATUS FT_SetChars(FT_HANDLE,BYTE,BYTE,BYTE,BYTE);
FT_STATUS FT_SetBaudRate(FT_HANDLE,DWORD);
FT_STATUS FT_ResetPort(FT_HANDLE);
