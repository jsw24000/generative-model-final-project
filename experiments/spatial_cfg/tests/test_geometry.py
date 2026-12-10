import unittest
import torch
from experiments.spatial_cfg.core.spatial import patchify, unpatchify, grid, recover, reconstruct, field_metrics


class GeometryTests(unittest.TestCase):
    def test_patch_identity(self):
        x = torch.arange(2*4*128*128).reshape(2, 4, 128, 128)
        self.assertTrue(torch.equal(x, unpatchify(patchify(x))))
        self.assertTrue(torch.equal(patchify(x)[0, 0], x[0, :, :2, :2].flatten()))

    def test_coordinate_recovery(self):
        yy, xx = torch.meshgrid(torch.arange(64.), torch.arange(64.), indexing='ij')
        field = (2*yy+3*xx).reshape(1, 4096, 1)
        for n in [64, 48, 32, 16]:
            coords, indices = grid(n)
            self.assertEqual(len(indices.unique()), n*n)
            out = recover(field[:, indices], coords)
            self.assertLess((out-field).abs().max().item(), 4e-5)
            self.assertTrue(torch.allclose(out[:, indices], field[:, indices]))

    def test_full_identity(self):
        x = torch.randn(2, 4, 128, 128)
        for mode in ['points', 'lowpass']:
            for level in ['token', 'latent']:
                self.assertTrue(torch.equal(x, reconstruct(x, 64, mode, level)))

    def test_output_projection_channel_order(self):
        raw=torch.arange(4*4*2*2*8).reshape(1,16,32)
        native=raw.reshape(1,4,4,2,2,8)
        native=torch.einsum('nhwpqc->nchpwq',native).reshape(1,8,8,8)
        tokens=raw.reshape(1,16,2,2,8).permute(0,1,4,2,3).reshape(1,16,32)
        self.assertTrue(torch.equal(unpatchify(tokens,4,4),native))
        self.assertTrue(torch.equal(tokens[:,:,:16],patchify(native[:,:4])))

    def test_metric_zero_and_scale(self):
        x=torch.zeros(1,4,8,8)
        z=field_metrics(x,x)
        self.assertEqual(float(z['relative_l2'][0]),0)
        self.assertEqual(float(z['cosine'][0]),1)
        self.assertTrue(bool(z['near_zero'][0]))
        x=torch.ones(1,4,8,8,dtype=torch.float16)
        m=field_metrics(x,2*x)
        self.assertEqual(m['relative_l2'].dtype,torch.float32)
        self.assertAlmostEqual(float(m['relative_l2'][0]),1)
        self.assertAlmostEqual(float(m['cosine'][0]),1)


if __name__ == '__main__':
    unittest.main()
