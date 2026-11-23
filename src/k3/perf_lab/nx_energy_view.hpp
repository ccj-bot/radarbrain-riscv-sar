#pragma once
#include <cstdint>

// Read-only interface between the remapper and the gray renderer. One owner per
// in-flight slot; the renderer must finish before the producer can reuse it.
struct NxEnergySpan {uint32_t begin,end;double lo,hi;};
struct NxEnergyView {
    static constexpr uint64_t version=0x4e58454e00000003ULL;
    uint64_t abi=version;
    int32_t size=0,nspan=0,ready=0;
    double top=0.; // negative: exceptional input; reconstruct the literal complex image
    const double* powers=nullptr;
    const float* powers32=nullptr; // only a proposed value; gray decisions near cuts use exact_magnitude
    const NxEnergySpan* spans=nullptr;
    const void* owner=nullptr;
    double (*exact_magnitude)(const void*,int)=nullptr;
    void (*copy_complex)(const void*,double*)=nullptr;
    // Optional: conservative cell bounds can precede actual powers. Only one
    // consumer owns a slot. Each parallel call to ensure_cell owns a distinct cell.
    void (*ensure_cell)(const void*,int)=nullptr;
    void (*ensure_samples)(const void*,const int32_t*,int)=nullptr; // null = all
};
