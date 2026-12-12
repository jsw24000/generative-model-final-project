# Local adapters of Diffusers 0.33.1 PixArt forward; see ../third_party/NOTICE.md.
# Original Diffusers portions Copyright HuggingFace Team, Apache-2.0.
"""Native blocks and projections; no installed source is changed."""
from .common import *


def encode(pipe,row):
    c,cm,u,um=pipe.encode_prompt(row['prompt'],True,negative_prompt='',device='cuda',
                                clean_caption=True,max_sequence_length=300)
    return torch.cat([u,c]),torch.cat([um,cm])


def native(pipe,x,text,t,mask):
    return pipe.transformer(x,encoder_hidden_states=text,timestep=t,encoder_attention_mask=mask,
                           added_cond_kwargs={'resolution':None,'aspect_ratio':None},return_dict=False)[0]


def prepare(m,x,text,t,mask):
    h=m.pos_embed(x)
    mod,embedded=m.adaln_single(t,{'resolution':None,'aspect_ratio':None},
                               batch_size=x.shape[0],hidden_dtype=h.dtype)
    text=m.caption_projection(text).reshape(x.shape[0],-1,h.shape[-1])
    mask=((1-mask.to(x.dtype))*-10000.).unsqueeze(1)
    return h,mod,embedded,text,mask


def blockcall(block,h,mod,text,mask):
    return block(h,attention_mask=None,encoder_hidden_states=text,encoder_attention_mask=mask,
                 timestep=mod,cross_attention_kwargs=None,class_labels=None)


def finish(m,h,embedded):
    b=h.shape[0]
    shift,scale=(m.scale_shift_table[None]+embedded[:,None]).chunk(2,dim=1)
    h=m.norm_out(h)*(1+scale)+shift
    out=m.proj_out(h)
    return out.reshape(b,-1,2,2,8).permute(0,1,4,2,3).reshape(b,-1,32)


def norm_sa(block,h,mod):
    shift,scale,*_=(block.scale_shift_table[None]+mod.reshape(h.shape[0],6,-1)).chunk(6,dim=1)
    return block.norm1(h)*(1+scale)+shift


def sa_with_context(block,hquery,hcontext,mod):
    return block.attn1(norm_sa(block,hquery,mod),encoder_hidden_states=norm_sa(block,hcontext,mod))


def kv_recovered_attention(block,hu,hc,mod,coords,idx):
    """Recover projected normalized K/V differences, reusing C projections.

    This differs from interpolating raw h and THEN applying LayerNorm.
    """
    attn=block.attn1
    nu,nc=norm_sa(block,hu,mod),norm_sa(block,hc,mod)
    q=attn.to_q(nu[:,idx]);kc,vc=attn.to_k(nc),attn.to_v(nc)
    ku,vu=attn.to_k(nu[:,idx]),attn.to_v(nu[:,idx])
    k=kc+recover((ku-kc[:,idx]).float(),coords).to(kc.dtype)
    v=vc+recover((vu-vc[:,idx]).float(),coords).to(vc.dtype)
    def heads(x):return x.reshape(x.shape[0],-1,attn.heads,x.shape[-1]//attn.heads).transpose(1,2)
    out=F.scaled_dot_product_attention(heads(q),heads(k),heads(v),dropout_p=0.,is_causal=False)
    out=out.transpose(1,2).reshape(q.shape[0],q.shape[1],-1).to(q.dtype)
    return attn.to_out[1](attn.to_out[0](out))


class ContextForward:
    """Real full-C + sparse-UC propagation with synchronized context operators.

    Both sparse paths use the same dense C reference and the same context
    construction. At recovery layers their difference is the independently
    propagated sparse U-C difference. Recovered nonanchors feed self-attention
    K/V, while Q, text attention and FFN stay sparse.
    """
    def __init__(self,m,mode='matched',every=1,side=32,layers=None,capture=False):
        self.m,self.mode,self.every,self.side,self.layers=m,mode,every,side,layers
        self.capture=capture
    def __call__(self,x,text,t,mask):
        m=self.m;h,mod,embedded,text,mask=prepare(m,x,text,t,mask)
        coords,idx=grid(self.side,device=x.device)
        hc=h[1:];hs=h[:,idx]
        for li,block in enumerate(m.transformer_blocks):
            reference=hc
            hc=blockcall(block,hc,mod[1:],text[1:],mask[1:])
            active=(li in self.layers) if self.layers is not None else li%self.every==0
            if active:
                if self.mode=='cshare':
                    context=reference.expand(2,-1,-1).clone();context[:,idx]=hs
                elif self.mode=='asym':
                    context=reference.expand(2,-1,-1)+recover((hs-reference[:,idx]).float(),coords).half()
                else:
                    difference=hs[:1].float()-hs[1:].float()
                    uctx=reference+recover(difference,coords).half()
                    # Same gather/scatter/computation for both paths. Anchors
                    # remain their propagated values; C nonanchors use full C.
                    context=torch.cat([uctx,reference.clone()]);context[:,idx]=hs
                old=block.attn1.forward
                def attention(norm_query,*args,**kwargs):
                    return old(norm_query,encoder_hidden_states=norm_sa(block,context,mod))
                block.attn1.forward=attention
                try:hs=blockcall(block,hs,mod,text,mask)
                finally:block.attn1.forward=old
            else:hs=blockcall(block,hs,mod,text,mask)
        c=unpatchify(finish(m,hc,embedded[1:]))[:,:4]
        output=finish(m,hs,embedded)[:,:,:16].float()
        if self.capture:self.last_tokens=output.detach()
        g=unpatchify(recover(output[1:]-output[:1],coords))
        return c,g


class ASC:
    """Fixed-plan ASC-inspired self-attention output sharing, not full DiTFastAttn."""
    def __init__(self,m,layers=None):self.m,self.layers=m,layers;self.originals=[]
    def __enter__(self):
        for li,b in enumerate(self.m.transformer_blocks):
            if self.layers is not None and li not in self.layers:continue
            old=b.attn1.forward
            def forward(h,*args,_old=old,**kwargs):
                if h.shape[0]!=2:return _old(h,*args,**kwargs)
                # Self attention encoder_hidden_states is None in native block.
                out=_old(h[1:],*args,**kwargs)
                return out.expand(2,-1,-1)
            self.originals.append((b.attn1,old));b.attn1.forward=forward
        return self
    def __exit__(self,*exc):
        for module,old in self.originals:module.forward=old
