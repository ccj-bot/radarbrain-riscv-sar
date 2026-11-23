"""Two equivalent RDA evaluations for a fixed strip, kept Dopplers and output grid."""
import numpy as np

class SelectedRDA:
    def __init__(self,p,forward_matrix=True):
        self.p=p;n=p['naz'];m=p['nm'];k=p['indices'].astype(np.float64)
        # Signed DFT frequencies give the same samples with smaller phase arguments.
        k=np.where(k>n//2,k-n,k)
        self.forward=np.exp((-2j*np.pi/n)*k[:,None]*(np.arange(m)-m//2)).astype('F') if forward_matrix else None
        dphase=(2j*np.pi/n)*k
        ix=p['ix']-n//2;w=p['wx']
        self.inverse=(np.exp(ix[:,None]*dphase)*((1-w[:,None])+w[:,None]*np.exp(dphase))/n).astype('F')
        self.rows=np.arange(len(k))[:,None]
    def render(self,h,fft_forward=None):
        p=self.p;strip=h[:,p['start']:p['stop']];n=p['naz'];m=p['nm']
        if fft_forward is None:
            if self.forward is None:raise ValueError('plan built for FFT forward')
            selected=self.forward@np.ascontiguousarray(strip)
        else:
            # Place the two halves directly where ifftshift would put them; range rows are contiguous FFT batches.
            buf=np.zeros((strip.shape[1],n),np.complex64)
            buf[:,:m-m//2]=strip[m//2:].T
            if m//2:buf[:,n-m//2:]=strip[:m//2].T
            selected=fft_forward(buf,axis=1)[:,p['indices']].T
        j=p['lower'];w=p['fraction']
        corrected=(selected[self.rows,j]*(1-w)+selected[self.rows,j+1]*w)*p['phase']*p['mask']
        return (self.inverse@corrected).T
