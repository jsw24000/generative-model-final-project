"""Instance-local wrappers. Native pipeline and installed sources stay untouched."""
from functools import wraps
import torch
from .spatial import patchify, unpatchify, reconstruct, recover, structure
from .forward import SparseForward


class Capture:
    def __init__(self, pipe, collect=False, mode='identity', side=64, phase='all', sparse=False):
        self.pipe, self.collect = pipe, collect
        self.mode, self.side, self.phase, self.sparse = mode, side, phase, sparse
        self.index = 0
        self.records, self.feature_maps = [], {}

    def __enter__(self):
        pipe = self.pipe
        self.original_forward, self.original_step = pipe.transformer.forward, pipe.scheduler.step
        self.handles = []
        self.adapter = SparseForward(pipe.transformer) if self.sparse else None
        if self.collect:
            for layer in [0, 13, 27]:
                def hook(module, args, output, layer=layer):
                    assert output.shape[0] == 2 and output.shape[1] == 4096
                    variance, gradient = structure(output[1:2])
                    self.feature_maps[f'hidden_{layer}_variance'] = variance[0].detach().cpu().half()
                    self.feature_maps[f'hidden_{layer}_gradient'] = gradient[0].detach().cpu().half()
                self.handles.append(pipe.transformer.transformer_blocks[layer].register_forward_hook(hook))

        @wraps(self.original_forward)
        def forward(hidden_states, *args, **kwargs):
            if self.sparse:
                assert not args and kwargs.get('return_dict') is False
                text, mask, timestep = kwargs['encoder_hidden_states'], kwargs['encoder_attention_mask'], kwargs['timestep']
                c_kwargs = {**kwargs, 'encoder_hidden_states': text[1:2],
                            'encoder_attention_mask': mask[1:2], 'timestep': timestep[1:2]}
                c = self.original_forward(hidden_states[1:2], **c_kwargs)[0]
                if self.mode == 'matched':
                    tokens, coords, indices = self.adapter.tokens(hidden_states, text, timestep, mask, self.side)
                    u, cs = tokens[:, :, :16].float().chunk(2)
                    gh = unpatchify(recover(cs-u, coords))
                else:
                    tokens, coords, indices = self.adapter.tokens(hidden_states[:1], text[:1], timestep[:1], mask[:1], self.side)
                    u = tokens[:, :, :16].float()
                    if self.mode == 'asym1':
                        gh = c[:, :4].float()-unpatchify(recover(u, coords))
                    else:
                        gh = unpatchify(recover(patchify(c[:, :4].float())[:, indices]-u, coords))
                self.c, self.gh = c[:, :4].detach(), gh
                # Native CFG sees two identical C predictions. The step wrapper
                # supplies the actual G_hat update; no full U is computed here.
                return (torch.cat([c, c]),)
            result = self.original_forward(hidden_states, *args, **kwargs)
            raw = result[0]
            assert raw.shape == (2, 8, 128, 128)
            self.u, self.c = raw[0:1, :4].detach(), raw[1:2, :4].detach()
            return result

        @wraps(self.original_step)
        def step(model_output, timestep, sample, *args, **kwargs):
            i = self.index % len(pipe.scheduler.timesteps)
            if self.collect:
                sigma = float(pipe.scheduler.sigmas[i])
                self.records.append({'x_t': sample.detach().cpu(), 'epsilon_c': self.c.cpu(),
                    'epsilon_u': self.u.cpu(), 'guidance': (self.c.float()-self.u.float()).cpu(),
                    'epsilon_cfg': model_output.detach().cpu(), 'timestep': int(timestep),
                    'sigma': sigma, 'features': dict(self.feature_maps)})
            active = self.phase == 'all' or (self.phase == 'early' and i < 7) or (self.phase == 'middle' and 7 <= i < 14) or (self.phase == 'late' and i >= 14)
            active = active or (self.phase == 'early6' and i < 6) or (self.phase == 'middle6' and 7 <= i < 13)
            if self.sparse:
                model_output = (self.c.float()+3.5*self.gh).to(model_output.dtype)
            elif active and self.mode == 'conditional':
                model_output = self.c
            elif active and self.mode == 'algebra':
                model_output = (self.c.float()+3.5*(self.c.float()-self.u.float())).to(model_output.dtype)
            elif active and self.mode != 'identity' and self.side != 64:
                g = self.c.float()-self.u.float()
                gh = reconstruct(g, self.side, self.mode)
                model_output = (self.c.float()+3.5*gh).to(model_output.dtype)
            self.index += 1
            return self.original_step(model_output, timestep, sample, *args, **kwargs)
        pipe.transformer.forward, pipe.scheduler.step = forward, step
        return self

    def __exit__(self, *exc):
        self.pipe.transformer.forward, self.pipe.scheduler.step = self.original_forward, self.original_step
        for handle in self.handles:
            handle.remove()

    def tensors(self):
        keys = ['x_t', 'epsilon_c', 'epsilon_u', 'guidance', 'epsilon_cfg']
        result = {key: torch.cat([r[key] for r in self.records]) for key in keys}
        result['timesteps'] = torch.tensor([r['timestep'] for r in self.records])
        result['sigmas'] = torch.tensor([r['sigma'] for r in self.records])
        result['log_snr'] = -2*result['sigmas'].log()
        result['features'] = {key: torch.stack([r['features'][key] for r in self.records]) for key in self.records[0]['features']}
        return result
