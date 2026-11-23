"""Resolve one completed NX frame and its frequency/geometry axes before building a K3 plan."""
from dataclasses import asdict, dataclass
import importlib.util
import math
from pathlib import Path

C = 299792458.
LAYOUT = 'I0I1I2I3Q0Q1Q2Q3-le-i16'
ARCHIVE_PRF = 1e6 / 256.51


def positive(d, k):
    v = d.get(k)
    if type(v) not in (float, int) or not math.isfinite(v) or v <= 0:
        raise ValueError(f'missing or invalid {k}')
    return float(v)


def equal(x, y):
    return math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-12)


@dataclass(frozen=True)
class FrameProfile:
    chirps: int
    samples: int
    prf_hz: float
    geometry: str
    range_span_m: float
    wavelength_m: float
    evidence: str
    adc_sample_rate_hz: float | None = None
    frequency_slope_mhz_per_us: float | None = None
    center_frequency_hz: float | None = None

    def report(self):
        step = self.range_span_m/self.samples
        return dict(asdict(self), range_step_m=step, first_range_m=step if self.geometry=='nx-legacy' else 0.,
                    zero_doppler_row=self.chirps//2, doppler_step_hz=self.prf_hz/self.chirps)


def snapshot_timing(path):
    # The same parser that wrote the capture contract; never follow a config_path
    # from a different machine. New manifests already carry these declarations.
    module = Path(__file__).resolve().parents[2]/'acquisition/radar_stack/profiles/timing.py'
    if not module.is_file():
        raise ValueError('keep src/acquisition/radar_stack/profiles/timing.py in the checkout to verify an old TI snapshot')
    spec = importlib.util.spec_from_file_location('_nx_capture_timing', module)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    return owner.derive_radar_timing(path)


def resolve_profile(m, mode='auto', snapshot=None):
    if mode not in ('auto','contract','nx-legacy'): raise ValueError('unknown geometry mode')
    if (m.get('schema')!='nx-radar-imaging-input/v1' or m.get('sample_encoding')!='little_endian_int16_complex'
            or m.get('frames_per_bin')!=1 or m.get('tx_sequence')!=[0]):
        raise ValueError('expected one complete single-TX0 little-endian complex frame')
    na,nr = m.get('chirps_per_frame'),m.get('adc_samples')
    if (type(na)!=int or type(nr)!=int or not 4<=na<=32768 or not 128<=nr<=32768 or nr%2
            or na*nr>8*1024*1024 or m.get('bytes_per_chirp')!=nr*16 or m.get('segment_bytes')!=na*nr*16):
        raise ValueError('inconsistent or unsupported chirp/sample/byte geometry')
    t = m.get('timing')
    if not isinstance(t,dict): raise ValueError('missing within-frame timing')
    prf = positive(t,'within_frame_prf_hz')
    archive_dims = (na,nr)==(128,1024) and equal(prf,ARCHIVE_PRF)
    # Previously generated, explicitly marked engineering stress fixtures carry
    # no RF calibration; reproduce their original renderer only.
    fixture = str(m.get('k3_test_provenance','')).startswith('mixed independent stress frames;')
    if archive_dims and fixture and set(t)=={'within_frame_prf_hz'} and mode!='contract':
        return FrameProfile(na,nr,prf,'nx-legacy',40.,3e8/76e9,'historical synthetic fixture')
    if (t.get('schema')!='nx-radar-physical-timing/v1' or t.get('adc_samples')!=nr or t.get('chirps_per_frame')!=na
            or t.get('unique_chirps_per_loop')!=1 or t.get('loop_count')!=na or t.get('selected_tx_masks')!=[1]
            or not isinstance(t.get('selected_chirp_indices'),list) or len(t['selected_chirp_indices'])!=1):
        raise ValueError('expected one repeated uniform chirp matching ADC dimensions and TX0')
    tc = positive(t,'chirp_period_us')
    if not equal(1e6/tc,prf): raise ValueError('chirp period and PRF disagree')
    if 'frame_period_ms' in t and positive(t,'frame_period_ms') < na*tc/1000*(1-1e-7):
        raise ValueError('chirps do not fit the declared frame period')
    fs,slope,fc = (positive(t,k) for k in ('adc_sample_rate_hz','frequency_slope_mhz_per_us','center_frequency_hz'))
    span = (C/2)*(fs/(slope*1e12))
    wavelength = C/fc
    if not (math.isfinite(span) and span>0 and math.isfinite(wavelength) and wavelength>0):
        raise ValueError('RF parameters do not define a finite positive range span and wavelength')
    for k,v in [('wavelength_m',wavelength),('max_unambiguous_range_m',span),('range_resolution_m',span/nr)]:
        if k in t and not equal(positive(t,k),v): raise ValueError(f'{k} disagrees with RF parameters')
    # Holding fast time and RF fixed, changing only M or PRI must not change the
    # range display convention. RF register changes must not round into this preset.
    same_rf=lambda x,y: math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12)
    archive_waveform = (nr==1024 and same_rf(fs,22500000.) and same_rf(slope,79.99956607818604)
                        and same_rf(fc,77900434112.54883))
    proof = t
    evidence = 'declared capture contract'
    if snapshot is not None and Path(snapshot).is_file():
        proof = snapshot_timing(snapshot)
        for k in ('adc_samples','chirps_per_frame','selected_chirp_indices','selected_tx_masks','profile_id',
                  'unique_chirps_per_loop','loop_count','adc_word_layout','selected_chirp_offsets_zero'):
            if k in t and t[k]!=proof[k]: raise ValueError(f'TI snapshot disagrees with {k}')
        for k in ('within_frame_prf_hz','chirp_period_us','adc_sample_rate_hz','frequency_slope_mhz_per_us','center_frequency_hz'):
            if not equal(positive(t,k),positive(proof,k)): raise ValueError(f'TI snapshot disagrees with {k}')
        evidence = 'TI snapshot and capture contract'
    legacy = mode=='nx-legacy' or (mode=='auto' and archive_waveform)
    if legacy and not archive_waveform: raise ValueError('nx-legacy requires the archived ADC and RF waveform')
    if (legacy and archive_dims and t['selected_chirp_indices']==[0] and
            'adc_word_layout' not in proof and 'selected_chirp_offsets_zero' not in proof):
        evidence = 'archived nominal contract; no TI snapshot'  # backward-compatible display only
    elif proof.get('adc_word_layout')!=LAYOUT or proof.get('selected_chirp_offsets_zero') is not True:
        raise ValueError('unverified wire layout or per-chirp RF/time offsets: supply the matching TI snapshot')
    return FrameProfile(na,nr,prf,'nx-legacy' if legacy else 'contract',
                        40. if legacy else span,3e8/76e9 if legacy else wavelength,evidence,fs,slope,fc)
