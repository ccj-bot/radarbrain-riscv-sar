"""Offline checks of chirp changes: every spectral bin, a wrapped aperture and calibrated fan axes."""
import argparse
import copy
from contextlib import ExitStack
import json
from pathlib import Path
import numpy as np
from bench_chirp_fft import compare, reference
from nx_cpu import NxFront, NxRemap
from nx_profile import C, LAYOUT, resolve_profile


def manifest(na,nr,prf,fs,slope,fc):
    return dict(schema='nx-radar-imaging-input/v1',sample_encoding='little_endian_int16_complex',
        frames_per_bin=1,tx_sequence=[0],chirps_per_frame=na,adc_samples=nr,raw_directory='raw',
        bytes_per_chirp=16*nr,segment_bytes=16*nr*na,
        timing=dict(schema='nx-radar-physical-timing/v1',selected_tx_masks=[1],selected_chirp_indices=[0],
                    profile_id=0,unique_chirps_per_loop=1,loop_count=na,chirps_per_frame=na,adc_samples=nr,
                    within_frame_prf_hz=prf,chirp_period_us=1e6/prf,frame_period_ms=1+1000*na/prf,
                    adc_sample_rate_hz=fs,frequency_slope_mhz_per_us=slope,center_frequency_hz=fc,
                    selected_chirp_offsets_zero=True,adc_word_layout=LAYOUT))


def check_rejections():
    m=manifest(63,512,3100.,18e6,65.,77e9)
    bad=[('tx_sequence',[0,1]),('segment_bytes',10),('frames_per_bin',2),('adc_samples',511),
         ('timing.within_frame_prf_hz',3900.),('timing.loop_count',64),('timing.selected_tx_masks',[1,2]),
         ('timing.selected_chirp_offsets_zero',False),('timing.adc_word_layout','Q first'),
         ('timing.wavelength_m',.01),('timing.frequency_slope_mhz_per_us',-65.),
         ('timing.center_frequency_hz',None),('timing.frame_period_ms',1.)]
    for path,val in bad:
        case=copy.deepcopy(m); key=path.split('.')[-1]
        (case['timing'] if '.' in path else case)[key]=val
        try: resolve_profile(case)
        except ValueError: continue
        raise AssertionError(f'accepted unsupported {path}')
    for na,prf in [(63,3500.),(128,1e6/256.51),(192,4500.)]:
        common=manifest(na,1024,prf,22.5e6,79.99956607818604,77900434112.54883)
        preview=resolve_profile(common);physical=resolve_profile(common,'contract')
        if (preview.geometry!='nx-legacy' or preview.range_span_m!=40. or
                abs(physical.range_span_m-42.15854307514357)>1e-10 or preview.report()['doppler_step_hz']!=prf/na):
            raise AssertionError('changing only slow time changed the range convention')
    try: resolve_profile(m,'nx-legacy')
    except ValueError: return len(bad)+1
    raise AssertionError('accepted historical renderer for changed RF')


def validate(libs):
    cases=[];rng=np.random.default_rng(82013)
    for na,nr,prf,fs,slope,fc in [(63,512,3100.,18e6,65.,77e9),(64,512,2500.,16e6,80.,76e9),
            (96,768,4200.,20e6,68.,78e9),(127,258,3500.,22.5e6,85.,79e9),
            (128,1024,3900.,22.5e6,80.,77.9e9),(192,1024,3200.,20e6,70.,78e9),
            (256,1024,3300.,23e6,83.,77.5e9)]:
        p=resolve_profile(manifest(na,nr,prf,fs,slope,fc))
        lane=len(cases)%4
        with ExitStack() as stack:
            ft=NxFront(libs/'libnx_front.so',na,nr,4,lane=lane,az_tile=16);stack.callback(ft.close)
            # All four wire lanes have different values. Expose indexing, sign
            # extension, edge masks, the partially filled tile and wrapped head.
            seq=rng.integers(-32768,32768,(na+5,nr,8),dtype='<i2')
            ref=reference(seq[:na],lane);err_full=compare(ft.full(seq[:na]),ref)
            ft.enable_packed();err_packed=compare(ft.complete(seq[:na]),ref)
            ft.reset();dt=1/prf;n=na//2
            if ft.push(seq[:n],0,np.arange(n)*dt,dt,'run') is not None:raise AssertionError('early frame')
            err_ring=compare(ft.push(seq[n:],n,np.arange(n,na+5)*dt,dt,'run'),reference(seq[-na:],lane))
            # Positive fast-time tone k and *negative* slow-time tone -3.
            k=nr//4
            tone=9000*np.exp(2j*np.pi*(np.arange(nr)[None,:]*k/nr-3*np.arange(na)[:,None]/na))
            words=np.zeros((na,nr,8),'<i2');words[:,:,lane]=np.rint(tone.real);words[:,:,lane+4]=np.rint(tone.imag)
            peak=np.unravel_index(np.abs(ft.full(words)).argmax(), (na,nr))
            if peak!=(na//2-3,k):raise AssertionError((peak,na,nr))
            # A linear complex field is reproduced by the natural spline. Its
            # real/imaginary parts encode range in metres and angle in degrees;
            # evaluate against Cartesian pixels, independently of the LUT code.
            speed,spacing=6.,.20
            rm=NxRemap(libs/'libnx_remap.so',na,nr,speed,prf,spacing,4,'spline-cell',
                       physical_axes=(p.range_span_m,p.wavelength_m));stack.callback(rm.close)
            delta=C*fs/(2*slope*1e12*nr)
            angle=np.degrees(np.arcsin(np.fft.fftshift(np.fft.fftfreq(na,dt))*C/(2*fc*speed)))
            z=np.arange(nr)[None,:]*delta+1j*angle[:,None]
            image=rm.apply(z);ny,nx=image.shape
            span=nr*delta
            if (ny,nx)!=(int(np.floor(span/spacing+.5))+1,int(np.floor(2*span/spacing+.5))+1):raise AssertionError('grid size')
            x=-span+np.arange(nx-1,-1,-1)[None,:]*spacing;y=np.arange(ny)[:,None]*spacing
            r=np.hypot(x,y);az=np.degrees(np.arctan2(x,y))
            mask=(r>2*delta)&(r<(nr-2)*delta)&(az>angle[1])&(az<angle[-2])&(np.abs(az)<59)
            if mask.sum()<100:raise AssertionError('inadequate field coverage')
            er=float(abs(image.real[mask]-r[mask]).max());ea=float(abs(image.imag[mask]-az[mask]).max())
            if max(er,ea)>1e-9:raise AssertionError((er,ea))
            cases.append(dict(shape=[na,nr],lane=lane,doppler_peak=int(peak[0]),range_peak=int(peak[1]),
                              full_error_over_peak=err_full,packed_error_over_peak=err_packed,wrapped_error_over_peak=err_ring,
                              checked_pixels=int(mask.sum()),range_error_m=er,angle_error_deg=ea))
    return dict(source='synthetic samples and analytic coordinate field; no sensor data',cases=cases,
                rejected_contracts=check_rejections())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--libs',type=Path,required=True)
    print(json.dumps(validate(parser.parse_args().libs),indent=2))
