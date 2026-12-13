import unittest
from experiments.spatial_cfg import stage3
from experiments.spatial_cfg.stage3.common import torch
from experiments.spatial_cfg.stage3.frequency import *
from experiments.spatial_cfg.core.spatial import patchify,unpatchify

class FrequencyTests(unittest.TestCase):
    def test_identity_and_corner(self):
        x=(-1.)**(torch.arange(64)[:,None]+torch.arange(64)[None,:]);x=x[None,None]
        self.assertTrue(torch.equal(coarse(x,64),x))
        self.assertLess(float(lowpass(x,32).abs().max()),1e-6)
        self.assertFalse(bool(radial_mask(64,.5,'cpu')[32,32]))
    def test_bandlimited_roundtrip(self):
        torch.manual_seed(9);x=torch.randn(2,16,64,64)
        for q in [8,16,32]:
            p=lowpass(x,q);y=down(x,q)
            self.assertLess(float((restore(y)-p).abs().max()),1e-6)
            self.assertLess(float((restore(y,method='bilinear')[...,::64//q,::64//q]-y).abs().max()),1e-6)
    def test_nyquist_alias_and_phase(self):
        t=torch.arange(64);x=torch.cos(2*torch.pi*8*t/64)[None,None,None].expand(1,1,64,64)
        self.assertLess(float(down(x,16).abs().max()),3e-6)
        x=torch.cos(2*torch.pi*7*t/64)[None,None,None].expand(1,1,64,64)
        self.assertLess(float((coarse(x,16)-x).abs().max()),3e-6)
    def test_parseval_and_channels(self):
        x=torch.randn(1,4,128,128);p=patchify(x)
        self.assertTrue(torch.equal(unpatchify(p),x))
        z=p.transpose(1,2).reshape(1,16,64,64);a=lowpass(z,16)
        self.assertAlmostEqual(float(z.square().sum()),float(a.square().sum()+(z-a).square().sum()),delta=.02)
        self.assertTrue(torch.equal(down(torch.ones_like(z),8),torch.ones(1,16,8,8)))


class CenteredSamplingTests(unittest.TestCase):
    def test_centered_bandlimited_roundtrip(self):
        from experiments.spatial_cfg.stage3.e11_alignment import translate
        x=torch.randn(1,16,64,64)
        for q in [16,32]:
            ideal=lowpass(x,q);offset=(64//q-1)/2
            shifted=translate(ideal,offset)
            samples=shifted[...,::64//q,::64//q]
            reconstructed=translate(restore(samples),-offset)
            self.assertLess(float((reconstructed-ideal).abs().max()),1e-6)

if __name__=='__main__':unittest.main()
