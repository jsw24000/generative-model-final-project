"""Cartesian anchor grids, coordinate-aware recovery and patch geometry."""
import torch
import torch.nn.functional as F


def patchify(x, patch=2):
    b, c, h, w = x.shape
    return x.reshape(b, c, h//patch, patch, w//patch, patch).permute(0, 2, 4, 1, 3, 5).reshape(b, (h//patch)*(w//patch), c*patch*patch)


def unpatchify(x, height=64, width=64, patch=2):
    b, n, d = x.shape
    assert n == height*width and d % (patch*patch) == 0
    return x.reshape(b, height, width, d//(patch*patch), patch, patch).permute(0, 3, 1, 4, 2, 5).reshape(b, d//(patch*patch), height*patch, width*patch)


def grid(side, size=64, device='cpu'):
    # Rounded endpoint-aligned Cartesian grid. Recovery uses actual coordinates,
    # rather than pretending the integer spacings are exactly uniform.
    coords = torch.linspace(0, size-1, side, device=device).round().long()
    assert coords.unique().numel() == side
    indices = (coords[:, None]*size + coords[None, :]).flatten()
    return coords, indices


def recover(samples, coords, size=64, nearest=False):
    """[B,n*n,D] -> [B,size*size,D], preserving Cartesian spatial identity."""
    n = len(coords)
    if n == size:
        return samples
    values = samples.reshape(samples.shape[0], n, n, -1)
    q = torch.arange(size, device=samples.device)
    hi = torch.searchsorted(coords.contiguous(), q).clamp(1, n-1)
    lo = hi-1
    weight = ((q-coords[lo]).float()/(coords[hi]-coords[lo])).clamp(0, 1)
    if nearest:
        chosen = torch.where(weight <= .5, lo, hi)
        return values[:, chosen[:, None], chosen[None, :]].reshape(samples.shape[0], size*size, -1)
    wy, wx = weight[None, :, None, None], weight[None, None, :, None]
    a, b = values[:, lo[:, None], lo[None, :]], values[:, lo[:, None], hi[None, :]]
    c, d = values[:, hi[:, None], lo[None, :]], values[:, hi[:, None], hi[None, :]]
    return ((a*(1-wx)+b*wx)*(1-wy)+(c*(1-wx)+d*wx)*wy).reshape(samples.shape[0], size*size, -1)


def reconstruct(field, side, mode='points', level='token'):
    if level == 'token':
        tokens = patchify(field)
        size = field.shape[-1]//2
        target = side
    else:
        size = field.shape[-1]
        target = side*2
        tokens = field.flatten(2).transpose(1, 2)
    if target == size:
        return field
    fmap = tokens.transpose(1, 2).reshape(field.shape[0], -1, size, size)
    if mode == 'lowpass':
        small = F.interpolate(fmap, size=(target, target), mode='area')
        out = F.interpolate(small, size=(size, size), mode='bilinear', align_corners=True)
        restored = out.flatten(2).transpose(1, 2)
    else:
        coords, indices = grid(target, size, field.device)
        restored = recover(tokens[:, indices], coords, size, nearest=mode == 'nearest')
    return unpatchify(restored, size, size) if level == 'token' else restored.transpose(1, 2).reshape_as(field)


def field_metrics(reference, estimate):
    """FP32 per-batch metrics. Norm floor 1e-8; NMSE denominator +1e-12."""
    a, b = reference.float().flatten(1), estimate.float().flatten(1)
    error = (a-b).square().sum(1)
    norm2 = a.square().sum(1)
    normb = b.square().sum(1)
    cosine = (a*b).sum(1)/(norm2*normb).sqrt().clamp_min(1e-12)
    cosine = torch.where((norm2 < 1e-16) & (normb < 1e-16), 1., cosine)
    return {'relative_l2': error.sqrt()/norm2.sqrt().clamp_min(1e-8),
            'nmse': error/(norm2+1e-12), 'rmse': (error/a.shape[1]).sqrt(),
            'cosine': cosine, 'near_zero': norm2.sqrt() < 1e-8}


def structure(tokens, size=64):
    """Mean squared local residual and neighbor gradient of vector-valued tokens."""
    x = tokens.float().transpose(1, 2).reshape(tokens.shape[0], -1, size, size)
    local = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, stride=1)
    variance = (x-local).square().mean(1)
    gradient = torch.zeros_like(variance)
    gradient[:, 1:] += (x[:, :, 1:]-x[:, :, :-1]).square().mean(1)
    gradient[:, :, 1:] += (x[:, :, :, 1:]-x[:, :, :, :-1]).square().mean(1)
    return variance.flatten(1), gradient.sqrt().flatten(1)
