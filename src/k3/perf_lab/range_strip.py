"""Compute the exact interval of a zero-padded IFFT needed by a fixed BP grid."""
import numpy as np

class RangeStrip:
    def __init__(self,x,y,ap,dr,nr,nfft):
        if nr<1 or nfft<max(nr,2) or dr<=0 or min(len(x),len(y),len(ap))==0: raise ValueError('invalid geometry')
        # One extra bin on either side handles rounding, including the upper interpolation sample.
        lo=max(0,min(nfft-2,int(np.floor(np.min(np.abs(y))/dr))-1))
        dx=max(abs(x.max()-ap.min()),abs(x.min()-ap.max()))
        hi=min(nfft,max(lo+2,int(np.ceil(np.hypot(dx,np.abs(y).max())/dr))+2))
        self.first=lo;self.nr=nr;self.nfft=nfft;self.count=hi-lo
        self.m=1<<(nr+self.count-2).bit_length()
        bins=np.arange(lo,hi);self.phase=np.exp((-1j*np.pi*(nr-1)/nfft)*bins)/nr
        self.use_czt=self.m < nfft//2
        if self.use_czt:
            k=np.arange(nr,dtype=np.float64);j=np.arange(self.count,dtype=np.float64)
            self.pre=np.exp((1j*np.pi/nfft)*(k*k+2*lo*k))
            indices=np.arange(-(nr-1),self.count,dtype=np.int64)
            kernel=np.zeros(self.m,np.complex128)
            kernel[indices%self.m]=np.exp((-1j*np.pi/nfft)*(indices.astype(float)**2))
            self.kernel=np.fft.fft(kernel)
            self.post=self.phase*np.exp((1j*np.pi/nfft)*j*j)
    def compress(self,echo):
        if echo.ndim!=2 or echo.shape[1]!=self.nr: raise ValueError('unexpected echo shape')
        if self.use_czt:
            f=np.fft.fft(echo*self.pre,n=self.m,axis=1)
            f*=self.kernel
            z=np.fft.ifft(f,axis=1)[:,:self.count]*self.post
        else:
            z=np.fft.ifft(echo,n=self.nfft,axis=1)[:,self.first:self.first+self.count]*(self.nfft*self.phase)
        return np.ascontiguousarray(z.real,dtype=np.float32),np.ascontiguousarray(z.imag,dtype=np.float32)
