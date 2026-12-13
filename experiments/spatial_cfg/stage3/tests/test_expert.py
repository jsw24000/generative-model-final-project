import unittest
from experiments.spatial_cfg import stage3
from experiments.spatial_cfg.stage3.common import torch
from experiments.spatial_cfg.stage3.expert.model import GuidanceExpert

class ExpertTests(unittest.TestCase):
    def test_trainable_zero_head_and_step_scale(self):
        for mode in ['xt','xc','hidden','all']:
            model=GuidanceExpert(q=16,inputs=mode,width=16,blocks=1)
            h=torch.randn(2,1152,32,32);x=torch.randn(2,16,64,64);c=torch.randn_like(x)
            t=torch.tensor([900,500]);step=torch.tensor([0,8])
            y=model(h,x,c,t,step)
            self.assertEqual(tuple(y.shape),(2,16,16,16));self.assertTrue(torch.equal(y,torch.zeros_like(y)))
            y.sum().backward();self.assertGreater(float(model.head.weight.grad.norm()),0)
            with torch.no_grad():
                model.head.bias.fill_(1);model.target_scale[8]=3
            y=model(h,x,c,t,step);self.assertEqual(float(y[0].mean()),1);self.assertEqual(float(y[1].mean()),3)

if __name__=='__main__':unittest.main()
