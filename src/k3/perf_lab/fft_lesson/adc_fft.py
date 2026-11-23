"""Read a completed NX frame with declared dimensions, reproduce the K3 front end and trace a bin.

Pure NumPy unless --k3-library is given. The input is a saved frame, not UDP packets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

M, N = 128, 1024
FRAME_BYTES = M * N * 8 * 2


def read_frame(path, chirps=M, samples=N):
    if not 4<=chirps<=32768 or not 128<=samples<=32768 or samples%2:
        raise ValueError('expected at least four chirps and an even ADC length >= 128')
    blob = Path(path).read_bytes()
    size=16*chirps*samples
    if len(blob) != size:
        raise ValueError(f'Expected one {size}-byte frame in the declared NX 4I+4Q format')
    words = np.frombuffer(blob, dtype='<i2').reshape(chirps,samples,8)
    return blob, words


def transform(words):
    # Axis 0 = slow time / chirp; axis 1 = fast-time ADC sample.
    x = words[:, :, 0].astype(np.float64) + 1j * words[:, :, 4]
    x[:, :100] = 0                        # transmission/file bytes are not altered
    r = np.fft.fft(x, axis=1)             # one 1024-point range DFT per chirp
    r[:, 1::2] *= -1                      # fixed sign convention of the NX front end
    r[:, :20] = 0
    r[:, -20:] = 0                       # keep the 1024 columns, set edges to zero
    d = np.fft.fft(np.fft.fftshift(r,axes=0), axis=0)
    s = np.fft.fftshift(d, axes=0)        # zero Doppler at row floor(chirps/2), including odd lengths
    return x, r, s


def parts(z):
    return [float(z.real), float(z.imag)]


def trace(blob, words, x, r, s, m=1, n=100, k=513, q=65):
    na,nr=x.shape
    if not (0 <= m < na and 0 <= n < nr and 0 <= k < nr and 0 <= q < na):
        raise ValueError('indices outside frame')
    b = (m*nr+n)*16; p = (q-na//2) % na
    # Independent direct sums for the illustrated bins, not another call to fft().
    a = np.sum(x[m] * np.exp(-2j*np.pi*k*np.arange(nr)/nr))
    direct_r = ((-1)**k)*a if 20 <= k < nr-20 else 0j
    # Reindex the direct sum for the time shift. For even na this
    # equals multiplying the unshifted DFT by (-1)**p; not so for odd na.
    direct_s = np.sum(r[:, k]*np.exp(-2j*np.pi*p*((np.arange(na)+na//2)%na)/na))
    np.testing.assert_allclose([r[m,k],s[q,k]], [direct_r,direct_s], rtol=1e-10, atol=1e-6)
    return {'m':m, 'n':n, 'k':k, 'output_q':q, 'unshifted_p':p, 'byte_offset':b,
            'bytes_hex':blob[b:b+16].hex(' '), 'words_I0_to_Q3':words[m,n].tolist(),
            'raw_IQ0':[int(words[m,n,0]),int(words[m,n,4])], 'after_zeroing':parts(x[m,n]),
            'range_m_k':parts(r[m,k]), 'spectrum_q_k':parts(s[q,k]),
            'direct_sum_abs_error':[float(abs(direct_r-r[m,k])),float(abs(direct_s-s[q,k]))]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bin',type=Path);p.add_argument('--k3-library',type=Path)
    p.add_argument('--chirps',type=int,default=M);p.add_argument('--samples',type=int,default=N)
    for name,default in [('m',1),('n',100),('k',None),('q',None)]:
        p.add_argument('--'+name,type=int,default=default)
    a=p.parse_args();blob,w=read_frame(a.bin,a.chirps,a.samples);x,r,s=transform(w)
    if a.k is None:a.k=a.samples//2+1
    if a.q is None:a.q=a.chirps//2+1
    rec={'source':a.bin.name,'dimensions':[a.chirps,a.samples],'sha256':hashlib.sha256(blob).hexdigest(),'bytes':len(blob),
         'numpy':np.__version__,'trace':trace(blob,w,x,r,s,a.m,a.n,a.k,a.q)}
    if a.k3_library:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from nx_cpu import NxFront
        nx=NxFront(a.k3_library,a.chirps,a.samples,4,lane=0,az_tile=16)
        try:
            actual=nx.full(w);cmp={}
            for label,ref,native in [('range',r,nx.ring),('range_doppler',s,actual)]:
                err=float(np.max(np.abs(native-ref)));peak=float(np.max(np.abs(ref)))
                if not (np.isfinite(err) and err <= 1e-11*max(peak,1.0)):
                    raise AssertionError((label,err,peak))
                cmp[label]={'complex_values':ref.size,'max_abs_difference':err,
                            'max_difference_over_reference_peak':err/peak if peak else 0.}
            rec['k3_fftw_check']={'lib_sha256':hashlib.sha256(a.k3_library.read_bytes()).hexdigest(),
                                 'az_tile':16,'comparison':cmp}
        finally:nx.close()
    print(json.dumps(rec,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
