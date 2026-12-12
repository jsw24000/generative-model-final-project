"""Controls for state isolation, feature-guided recovery and projection identity."""
import copy
import unittest
from experiments.spatial_cfg.stage2.common import torch, F, grid, recover, patchify, spectrum, band_errors
from experiments.spatial_cfg.stage2.e7_guided_recovery import guided, neighbors


class Controls(unittest.TestCase):
    def test_frequency_boundary_and_parseval(self):
        yy=torch.arange(64,dtype=torch.float32)[:,None]
        wave=torch.sin(2*torch.pi*16*yy/64).expand(64,64).reshape(1,4096,1).expand(1,4096,16)
        power=spectrum(wave);error=band_errors(wave,torch.zeros_like(wave))
        self.assertGreater(power['high'],.99999)
        self.assertAlmostEqual(sum(power.values()),1.,places=5)
        self.assertAlmostEqual(error['high_error_energy_over_g'],1.,places=5)
        self.assertAlmostEqual(sum(error.values()),1.,places=5)

    def test_patch_projection_identity_fp32(self):
        torch.manual_seed(3)
        x=torch.randn(2,4,128,128);w=torch.randn(32,4,2,2);b=torch.randn(32)
        _,idx=grid(32)
        reference=F.conv2d(x,w,b,stride=2).flatten(2).transpose(1,2)[:,idx]
        patches=patchify(x)[:,idx].reshape(-1,4,2,2)
        extracted=F.conv2d(patches,w,b,stride=2).reshape(2,1024,32)
        self.assertTrue(torch.allclose(reference,extracted,atol=1e-5,rtol=1e-5))

    def test_scheduler_counterfactual_history_isolation(self):
        from diffusers import DPMSolverMultistepScheduler
        sched=DPMSolverMultistepScheduler(num_train_timesteps=1000,solver_order=2)
        sched.set_timesteps(20);x=torch.randn(1,4,8,8)
        sched.step(torch.ones_like(x),sched.timesteps[0],x)
        before=copy.deepcopy(sched);a=copy.deepcopy(before);b=copy.deepcopy(before)
        y=a.step(torch.ones_like(x),sched.timesteps[1],x).prev_sample
        b.step(torch.zeros_like(x),sched.timesteps[1],x)
        z=copy.deepcopy(before).step(torch.ones_like(x),sched.timesteps[1],x).prev_sample
        self.assertTrue(torch.equal(y,z));self.assertEqual(sched.step_index,1)
        self.assertTrue(torch.equal(sched.model_outputs[-1],before.model_outputs[-1]))

    def test_guided_anchors_exact_and_constant_preserved(self):
        choice,dist=neighbors('cpu');_,idx=grid(32)
        obs=torch.ones(1,1024,16)*2.3;feat=torch.randn(1,4096,8)
        out=guided(obs,feat,idx,choice,dist)
        self.assertTrue(torch.equal(out[:,idx],obs))
        self.assertLess(float((out-2.3).abs().max()),1e-5)

    def test_residual_recovery_identity(self):
        co,idx=grid(32);history=torch.randn(1,4096,16);target=2*history+3
        restored=2*history+recover((target-2*history)[:,idx],co)
        self.assertTrue(torch.allclose(restored,target,atol=1e-6))


if __name__=='__main__':unittest.main()
