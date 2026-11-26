"""Edit a per-run copy of a TI basic-frame profile; keep both complex-sample fields in sync."""
from math import ceil, isfinite
from radar_stack.profiles.sync import _first_assignment_int, _replace_assignment, _replace_profile0_assignment
from radar_stack.profiles.timing import _parse_sections, derive_radar_timing, _SLOPE_LSB_HZ_PER_US

KEYS=('chirp_start','chirp_end','loops','frames','period_5ns','frame_sample_words',
      'profile','tx_mask','samples','rate_ksps','idle_10ns','ramp_10ns','adc_start_10ns',
      'slope_code','start_freq_code')

def registers(path,frames):
    ps,cs,f=_parse_sections(path);c=cs[f['chirpStartIdxFCF']]
    p=next(p for p in ps if p['profileId']==c['profileIdCPCFG'])
    return dict(zip(KEYS,(f['chirpStartIdxFCF'],f['chirpEndIdxFCF'],f['loopCount'],frames,
        f['periodicity'],f['numAdcSamples'],p['profileId'],c['txEnable'],p['numAdcSamples'],
        p['digOutSampleRate'],p['idleTimeConst'],p['rampEndTime'],p['adcStartTimeConst'],
        p['freqSlopeConst'],p['startFreqConst'])))

def configure(path,*,chirps=None,frame_hz=None,pri_us=None,samples=None,fs_msps=None,slope=None):
    t=derive_radar_timing(path);m=chirps if chirps is not None else t['chirps_per_frame']
    if t['unique_chirps_per_loop']!=1 or t['selected_tx_masks']!=[1] or t['profile_id']!=0:
        raise ValueError('expected a repeated TX0 chirp on profile 0')
    if not 4<=m<=255:raise ValueError('basic AWR2243 single-chirp frame supports 1..255 loops (K3 imaging needs >=4)')
    if samples is not None and (samples%2 or not 128<=samples<=4096):
        raise ValueError('K3 capture expects an even ADC length in 128..4096')
    if any(v is not None and (not isfinite(v) or v<=0) for v in (frame_hz,pri_us,fs_msps,slope)):
        raise ValueError('waveform arguments must be positive')
    original=path.read_text();lines=original.splitlines(keepends=True)
    if any(_first_assignment_int(lines,k)!=0 for k in ('LinkAdvChirpTest','LinkAdvanceFrameTest','TransferMode')):
        raise ValueError('this capture mode uses SPI and basic frames/chirps only')
    def frame(k,v):
        if not _replace_assignment(lines,'rlFrameCfg_t',k,v):raise ValueError('missing frame '+k)
    def profile(k,v):
        if not _replace_profile0_assignment(lines,k,v):raise ValueError('missing profile '+k)
    if chirps is not None:frame('loopCount',m)
    if samples is not None:
        profile('numAdcSamples',samples);frame('numAdcSamples',2*samples)
    if fs_msps is not None:profile('digOutSampleRate',round(fs_msps*1000))
    if slope is not None:profile('freqSlopeConst',round(slope*1e6/_SLOPE_LSB_HZ_PER_US))
    tc=t['chirp_period_us']
    if pri_us is not None:
        idle=round((pri_us-t['ramp_end_time_us'])*100)
        if idle<0:raise ValueError('PRI shorter than ramp')
        profile('idleTimeConst',idle);tc=idle*.01+t['ramp_end_time_us']
    min_ticks=ceil((m*tc+300)*200-1e-6)
    old_ticks=round(t['frame_period_ms']*200000)
    if frame_hz is not None:
        ticks=round(2e8/frame_hz)
        if ticks<min_ticks:raise ValueError(f'{m} chirps at {tc:g} us cannot fit {frame_hz:g} Hz plus the 300 us frame gap')
        frame('periodicity',ticks)
    elif old_ticks<min_ticks:
        frame('periodicity',ceil((m*tc+500)*200))
    edited=''.join(lines)
    if original!=edited:path.write_text(edited)
    return derive_radar_timing(path)
