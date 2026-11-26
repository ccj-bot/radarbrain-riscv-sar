#include "mmw_example_nonos.h"
#include <cstdint>

// Reuse the NX control functions; initialization does not write firmware or flash.
extern "C" int k3_radar_init(const char* config){return MMWL_App_init(1,config,false);}
extern "C" int k3_radar_frames(unsigned short n){return MMWL_App_setFrameCfg(1,n);}
extern "C" int k3_radar_start(){return MMWL_App_startSensor(1);}
extern "C" int k3_radar_stop(){return MMWL_App_stopSensor(1);}
extern "C" int k3_radar_running(){return MMWL_App_isSensorStarted();}
extern "C" int k3_radar_off(){return MMWL_App_poweroff(1);}
// Read the programmed registers back from the device, not from the host config.
extern "C" int k3_radar_readback(uint32_t* out){
    rlFrameCfg_t f{};rlChirpCfg_t c{};rlProfileCfg_t p{};
    int rc=rlGetFrameConfig(1,&f);if(rc)return rc;
    rc=rlGetChirpConfig(1,f.chirpStartIdx,f.chirpStartIdx,&c);if(rc)return rc;
    rc=rlGetProfileConfig(1,c.profileId,&p);if(rc)return rc;
    uint32_t fields[]={f.chirpStartIdx,f.chirpEndIdx,f.numLoops,f.numFrames,f.framePeriodicity,
        f.numAdcSamples,p.profileId,c.txEnable,p.numAdcSamples,p.digOutSampleRate,p.idleTimeConst,
        p.rampEndTime,p.adcStartTimeConst,static_cast<uint32_t>(p.freqSlopeConst),p.startFreqConst};
    for(unsigned i=0;i<sizeof(fields)/sizeof(*fields);i++)out[i]=fields[i];
    return 0;
}
