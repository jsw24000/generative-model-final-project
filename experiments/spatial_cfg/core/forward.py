# Portions adapted from Hugging Face Diffusers 0.33.1.
# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0:
# http://www.apache.org/licenses/LICENSE-2.0
# Distributed on an AS IS basis, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
"""Local adaptation of Diffusers 0.33.1 PixArtTransformer2DModel.forward.

Only differences: gather AFTER native pos_embed; retain token outputs instead
of requiring a dense unpatchify. All 28 original attention/FFN blocks are used.
"""
import torch
from .spatial import grid, recover, unpatchify


class SparseForward:
    def __init__(self, model):
        self.model = model
        self.patch = model.config.patch_size
        assert self.patch == 2 and model.config.out_channels == 8
        unsupported = [(name, type(module).__name__) for name, module in model.transformer_blocks.named_modules()
                       if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv1d))]
        if unsupported:
            raise RuntimeError(f'Unsupported spatial modules: {unsupported}')

    def tokens(self, latent, encoder_hidden_states, timestep, encoder_attention_mask, side):
        m = self.model
        b = latent.shape[0]
        size = latent.shape[-1]//self.patch
        coords, indices = grid(side, size, latent.device)
        mask = encoder_attention_mask
        if mask is not None and mask.ndim == 2:
            mask = ((1-mask.to(latent.dtype))*-10000.).unsqueeze(1)
        hidden = m.pos_embed(latent)[:, indices]
        t, embedded = m.adaln_single(timestep, {'resolution': None, 'aspect_ratio': None},
                                     batch_size=b, hidden_dtype=hidden.dtype)
        text = m.caption_projection(encoder_hidden_states).view(b, -1, hidden.shape[-1])
        for block in m.transformer_blocks:
            hidden = block(hidden, attention_mask=None, encoder_hidden_states=text,
                           encoder_attention_mask=mask, timestep=t,
                           cross_attention_kwargs=None, class_labels=None)
        shift, scale = (m.scale_shift_table[None]+embedded[:, None].to(m.scale_shift_table.device)).chunk(2, dim=1)
        hidden = m.norm_out(hidden)
        hidden = hidden*(1+scale.to(hidden.device))+shift.to(hidden.device)
        raw = m.proj_out(hidden)
        # Projection order is patch_row, patch_col, output_channel (NOT C,p,p).
        return raw.reshape(b, side*side, 2, 2, 8).permute(0, 1, 4, 2, 3).reshape(b, side*side, 32), coords, indices

    def dense(self, latent, text, timestep, mask, side):
        tokens, coords, _ = self.tokens(latent, text, timestep, mask, side)
        return unpatchify(recover(tokens.float(), coords), patch=2).to(latent.dtype)
