"""Build and certify a reusable short-stencil inverse on a restricted Doppler support.
Each output still represents the original interpolation of two full-IFFT sample positions.
"""
import math
from pathlib import Path
import numpy as np

def stencil(n,indices,ix,wx,L,taps,check='analytic'):
    ix=np.asarray(ix,dtype=np.float64)-n//2;w=np.asarray(wx,dtype=np.float64)
    if taps<2 or taps>L or not 0<L<=n:raise ValueError('invalid coarse transform')
    k=np.where(indices>n//2,indices-n,indices)
    if np.max(abs(k))*2>=L:raise ValueError('coarse transform would alias supported Doppler bins')
    t0=ix*(L/n);t1=(ix+1)*(L/n)
    left=np.floor((t0+t1)*.5).astype(int)-(taps//2-1);j=left[:,None]+np.arange(taps)
    def weights(t):
        v=np.ones(j.shape,np.float64)
        for a in range(taps):
            for b in range(taps):
                if a!=b:v[:,a]*=(t-j[:,b])/(a-b)
        return v
    coeff64=(1-w[:,None])*weights(t0)+w[:,None]*weights(t1)
    coeff=np.ascontiguousarray(coeff64.T,'f');starts=np.ascontiguousarray(left%L,'i4')
    # Lagrange remainder separately for real and imaginary Fourier modes.
    # Add the l1 perturbation of the coefficients actually stored as float32.
    mag=(np.abs(1-w)*np.prod(abs(t0[:,None]-j),axis=1)+np.abs(w)*np.prod(abs(t1[:,None]-j),axis=1))
    omega=float(2*np.pi*np.max(np.abs(k))/L)
    bound=float(np.max(np.sqrt(2.)*(omega**taps/math.factorial(taps))*mag+np.sum(abs(coeff64-coeff.T),axis=1)))
    if check=='exhaustive':
        measured=0.
        # Bound the coefficient error over *all* retained DFT modes, independent of this frame's echo.
        # Evaluate the very float32 tap coefficients which the native kernel will receive.
        for begin in range(0,len(k),64):
            kk=k[begin:begin+64];om=(2j*np.pi/L)*kk
            approx=np.zeros((len(ix),len(kk)),np.complex128)
            for a in range(taps):approx+=coeff[a,:,None]*np.exp(j[:,a,None]*om)
            truth=(1-w[:,None])*np.exp(t0[:,None]*om)+w[:,None]*np.exp(t1[:,None]*om)
            measured=max(measured,float(abs(approx-truth).max()))
        if measured>bound+5e-10:raise RuntimeError(('invalid theoretical coefficient bound',measured,bound))
    return starts,coeff,bound

def band_stencil(n,indices,ix,wx,L,taps):
    """Fit real fractional-delay weights on a band; certify the stored floats on *every* used mode and pixel.

    Absolute image error from these coefficients is <= returned bound * sum(abs(spectrum))/n,
    before FFT and summation roundoff. This is not a per-pixel relative bound at dark pixels.
    """
    if taps<2 or not taps<=L<=n:raise ValueError('invalid band interpolator')
    k=np.where(indices>n//2,indices-n,indices)
    if not len(k) or max(abs(k))*2>=L:raise ValueError('coarse inverse would alias')
    ix=np.asarray(ix,np.float64)-n//2;w=np.asarray(wx,np.float64)
    t0=ix*(L/n);t1=(ix+1)*(L/n);left=np.floor((t0+t1)*.5).astype('i8')-(taps//2-1)
    u0=t0-left;u1=t1-left;nodes=np.arange(taps)
    # Concentrate design samples near the band edges. Design grid is independent of the echo.
    om=(2*np.pi*max(abs(k))/L)*np.cos(np.linspace(0,np.pi,max(65,4*taps)))
    basis=np.exp(1j*om[:,None]*nodes)
    desired=(1-w)*np.exp(1j*om[:,None]*u0)+w*np.exp(1j*om[:,None]*u1)
    weights=np.linalg.lstsq(np.vstack((basis.real,basis.imag)),np.vstack((desired.real,desired.imag)),rcond=1e-12)[0]
    actual=np.ascontiguousarray(weights,'f')
    if not np.isfinite(actual).all() or np.max(np.sum(abs(actual),axis=0))>8:raise ValueError('ill-conditioned interpolation weights')
    om=2*np.pi*k/L;cert=0.
    for i in range(0,len(k),64):
        f=om[i:i+64,None]
        calc=np.exp(1j*f*nodes)@actual.astype(np.float64)
        target=(1-w)*np.exp(1j*f*u0)+w*np.exp(1j*f*u1)
        cert=max(cert,float(np.max(abs(calc-target))))
    return np.ascontiguousarray(left%L,'i4'),actual,cert

class InverseLut:
    def __init__(self,library,plan,L,taps,threads=4,max_basis_error=2e-6,design='lagrange'):
        import ctypes,weakref
        ns=plan['indices'];n=plan['naz'];self.shape=plan['lower'].shape
        self.geometry=(n,*(np.array(plan[key],copy=True) for key in ('indices','ix','wx')))
        self.ny=self.shape[1];self.nx=len(plan['ix'])
        if design not in ('lagrange','band'):raise ValueError('unknown interpolation method')
        make=stencil if design=='lagrange' else band_stencil
        self.starts,self.weights,self.bound=make(n,ns,plan['ix'],plan['wx'],L,taps)
        if self.bound>max_basis_error:raise ValueError(f'coefficient error {self.bound:g} > {max_basis_error:g}')
        lib=self.lib=ctypes.CDLL(str(Path(library).resolve()));I=ctypes.c_int;P=ctypes.c_void_p
        lib.inv_create.argtypes=[I,I,I,I,I,I,I,P,P,P];lib.inv_create.restype=P
        lib.inv_execute.argtypes=[P,P,P];lib.inv_execute.restype=None;lib.inv_free.argtypes=[P];lib.inv_free.restype=None
        freq=np.ascontiguousarray(np.where(ns>n//2,ns-n,ns)%L,np.int32)
        self.handle=lib.inv_create(n,L,len(ns),self.nx,self.ny,taps,threads,freq.ctypes.data,self.starts.ctypes.data,self.weights.ctypes.data)
        if not self.handle:raise RuntimeError('inverse FFT plan rejected')
        self._release=weakref.finalize(self,lib.inv_free,self.handle)
    def close(self):self._release()
    def matches(self,plan):
        n,k,x,w=self.geometry
        return n==plan['naz'] and self.shape==plan['lower'].shape and all(np.array_equal(a,b) for a,b in ((k,plan['indices']),(x,plan['ix']),(w,plan['wx'])))
    def apply(self,corrected,out=None):
        if not self._release.alive or corrected.shape!=self.shape or corrected.dtype!=np.complex64:raise ValueError('wrong corrected spectrum')
        c=np.ascontiguousarray(corrected);o=np.empty((self.ny,self.nx),dtype='F') if out is None else out
        if o.shape!=(self.ny,self.nx) or o.dtype!=np.complex64 or not o.flags.c_contiguous or not o.flags.writeable or np.shares_memory(c,o):raise ValueError('invalid inverse output')
        self.lib.inv_execute(self.handle,c.ctypes.data,o.ctypes.data);return o
