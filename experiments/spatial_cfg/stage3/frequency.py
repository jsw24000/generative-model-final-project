"""Radial token-space lowpass, strict Nyquist boundary, periodic sampling.

q=64 is an explicit identity, not a radius-.5 disk. Coarse samples are at
original coordinates j*64/q (origin aligned). Bilinear uses those same
coordinates with periodic boundaries. FFT resizing never transforms channels.

Fourier interpolation uses the rectangular per-axis Nyquist support. Teacher
labels are radially projected before sampling, so their corner energy is zero.
Arbitrary student errors are not silently projected onto that radial subspace;
residual corner energy is included in the measured frequency-band errors.
"""
import torch
import torch.nn.functional as F


def radial_mask(n, cutoff, device):
    f=torch.fft.fftfreq(n,device=device)
    return (f[:,None].square()+f[None,:].square()) < cutoff**2


def lowpass(x,q):
    if q==x.shape[-1]:return x.float()
    n=x.shape[-1]
    return torch.fft.ifft2(torch.fft.fft2(x.float())*radial_mask(n,q/(2*n),x.device)).real


def down(x,q):
    n=x.shape[-1];assert n%q==0
    return lowpass(x,q)[...,::n//q,::n//q].contiguous()


def restore(y,n=64,method='fourier'):
    q=y.shape[-1]
    if q==n:return y.float()
    if method=='bilinear':
        # Periodic cell at the right/bottom edge; origin aligned, no half-pixel shift.
        # Explicit periodic bilinear weights avoid F.interpolate half-pixel coordinates.
        p=torch.arange(n,device=y.device)/ (n//q);a=p.long();b=(a+1)%q;w=p-a
        return ((y[...,a[:,None],a[None,:]]*(1-w)[None,None,None,:]+y[...,a[:,None],b[None,:]]*w[None,None,None,:])*(1-w)[None,None,:,None]
               +(y[...,b[:,None],a[None,:]]*(1-w)[None,None,None,:]+y[...,b[:,None],b[None,:]]*w[None,None,None,:])*w[None,None,:,None]).float()
    assert method=='fourier'
    # Remove exact coarse Nyquist axes: strict radial cutoff gave zero there.
    spec=torch.fft.fftshift(torch.fft.fft2(y.float(),norm='forward'),dim=(-2,-1))
    spec=spec.clone();spec[...,0,:]=0;spec[...,:,0]=0
    pad=(n-q)//2
    return torch.fft.ifft2(torch.fft.ifftshift(F.pad(spec,(pad,pad,pad,pad)),dim=(-2,-1)),norm='forward').real


def coarse(x,q,method='fourier'):return restore(down(x,q),x.shape[-1],method)


def band_metrics(g,h):
    error=torch.fft.fft2(h.float()-g.float(),norm='ortho').abs().square()
    power=torch.fft.fft2(g.float(),norm='ortho').abs().square()
    n=g.shape[-1];lo=radial_mask(n,.125,g.device);mid=radial_mask(n,.25,g.device)&~lo
    masks={'low':lo,'mid':mid,'high':~(lo|mid)}
    return {name+'_relative_l2':float((error[...,mask].sum()/power[...,mask].sum().clamp_min(1e-12)).sqrt()) for name,mask in masks.items()}
