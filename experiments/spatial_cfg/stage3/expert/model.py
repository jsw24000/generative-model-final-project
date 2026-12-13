"""Small frozen-backbone guidance CNN; raw feature pooling precedes projection."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__();self.net=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
    def forward(self,x):return x+self.net(x)


class GuidanceExpert(nn.Module):
    def __init__(self,q=32,layer=13,inputs='all',width=64,blocks=3,linear=False):
        super().__init__();self.q=q;self.layer=layer;self.inputs=inputs
        self.config=dict(q=q,layer=layer,inputs=inputs,width=width,blocks=blocks,linear=linear)
        in_ch=(1152 if inputs in ['all','hidden'] else 0)+(16 if inputs=='xt' else 32 if inputs in ['xc','all'] else 0)
        self.proj=nn.Conv2d(in_ch,width,1)
        self.time=nn.Sequential(nn.Linear(16,width),nn.SiLU(),nn.Linear(width,width))
        self.body=nn.Identity() if linear else nn.Sequential(*[Residual(width) for _ in range(blocks)])
        self.head=nn.Conv2d(width,16,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.register_buffer('target_scale',torch.ones(20))
        self.register_buffer('input_scale',torch.ones(in_ch))
    def forward(self,h,x,c,t,step):
        dtype=self.proj.weight.dtype
        chunks=[]
        if self.inputs in ['all','hidden']:chunks.append(h)
        if self.inputs in ['xt','xc','all']:chunks.append(x)
        if self.inputs in ['xc','all']:chunks.append(c)
        # Stored features already pooled on GPU; deployment uses same area pooling.
        v=torch.cat([F.adaptive_avg_pool2d(z,(self.q,self.q)) for z in chunks],1).float()
        v=(v/self.input_scale.float()[None,:,None,None].clamp_min(1e-3)).to(dtype)
        t=t.float().reshape(-1,1)/1000
        freqs=2**torch.arange(8,device=t.device,dtype=torch.float32)[None]*math.pi
        te=torch.cat([(t*freqs).sin(),(t*freqs).cos()],1)
        v=self.proj(v)+self.time(te.to(dtype))[:,:,None,None]
        y=self.head(self.body(v))
        return y.float()*self.target_scale.float()[step].reshape(-1,1,1,1)
