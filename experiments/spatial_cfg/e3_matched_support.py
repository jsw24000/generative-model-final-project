"""True sparse-token forward correctness, same-state errors and closed-loop tests."""
import argparse
import json
import time
import numpy as np
import torch
from .core.runtime import setup, load_pipeline, open_run, stamp, gpu_guard, generate, decode, write_json
from .core.forward import SparseForward
from .core.instrument import Capture
from .core.spatial import grid, recover, patchify, unpatchify, field_metrics


def encode(pipe, row):
    with torch.inference_mode():
        c, cm, u, um = pipe.encode_prompt(row['prompt'], True, negative_prompt='', device='cuda',
                                         clean_caption=True, max_sequence_length=300)
    return torch.cat([u, c]), torch.cat([um, cm])


def full(pipe, x, text, t, mask):
    return pipe.transformer(x, encoder_hidden_states=text, timestep=t,
                            encoder_attention_mask=mask,
                            added_cond_kwargs={'resolution': None, 'aspect_ratio': None}, return_dict=False)[0]


def run(name, smoke=False):
    root = setup()
    dest, rows = open_run(root, name, smoke)
    pipe = load_pipeline(root)
    adapter = SparseForward(pipe.transformer)
    all_results = []
    validation = []
    for ri, row in enumerate(rows):
        gpu_guard()
        sample = dest/'samples'/row['id']
        path = sample/'e3_same_state.json'
        if path.exists():
            all_results.extend(json.loads(path.read_text()))
            continue
        trace = torch.load(sample/'trajectory.pt', weights_only=True)
        text, mask = encode(pipe, row)
        metrics = []
        with torch.inference_mode():
            if ri == 0:
                bx=trace['x_t'][0:1].cuda().repeat(2,1,1,1)
                bt=trace['timesteps'][0:1].cuda().expand(2)
                batched=full(pipe,bx,text,bt,mask)
                separate=torch.cat([full(pipe,bx[j:j+1],text[j:j+1],bt[j:j+1],mask[j:j+1]) for j in range(2)])
                stamp(dest,'batch_scheduling_numerics',{'max_abs':float((batched-separate).abs().max()),
                      'relative_l2':float((batched.float()-separate.float()).norm()/batched.float().norm())})
                support_checks=[]
                for si in [0,9,19]:
                    sx=trace['x_t'][si:si+1].cuda().repeat(2,1,1,1)
                    st=trace['timesteps'][si:si+1].cuda().expand(2)
                    delta=float((full(pipe,sx,text,st,mask)-adapter.dense(sx,text,st,mask,64)).abs().max())
                    assert delta==0,delta
                    support_checks.append({'step':si,'raw_all8_channel_linf':delta})
                stamp(dest,'e3_full_support_checks',{'status':'passed','checks':support_checks})
            if smoke:
                x = trace['x_t'][0:1].cuda().repeat(2, 1, 1, 1)
                t = trace['timesteps'][0:1].cuda().expand(2)
                original = full(pipe, x, text, t, mask)
                adapted = adapter.dense(x, text, t, mask, 64)
                error = float((original-adapted).abs().max())
                assert error == 0, error
                counts = []
                hooks = [b.register_forward_pre_hook(lambda module, args: counts.append(int(args[0].shape[1]))) for b in pipe.transformer.transformer_blocks]
                for n in [48, 32, 16]:
                    counts.clear()
                    tokens, _, _ = adapter.tokens(x, text, t, mask, n)
                    assert counts == [n*n]*28 and torch.isfinite(tokens).all()
                    validation.append({'id': row['id'], 'side': n, 'block_tokens': counts.copy(),
                                       'full_token_linf': error, 'branches': 2, 'same_support': True})
                for handle in hooks:
                    handle.remove()
            for step in range(20):
                x = trace['x_t'][step:step+1].cuda().repeat(2, 1, 1, 1)
                t = trace['timesteps'][step:step+1].cuda().expand(2)
                c = patchify(trace['epsilon_c'][step:step+1].cuda().float())
                u = patchify(trace['epsilon_u'][step:step+1].cuda().float())
                g = c-u
                for n in [48, 32, 16]:
                    sparse, coords, indices = adapter.tokens(x, text, t, mask, n)
                    su, sc = sparse[:, :, :16].float().chunk(2)
                    bc, bu = sc-c[:, indices], su-u[:, indices]
                    diff = bc-bu
                    oracle = recover(g[:, indices], coords)
                    candidates = {'oracle': oracle, 'asym1': c-recover(su, coords),
                                  'asym2': recover(c[:, indices]-su, coords),
                                  'matched': recover(sc-su, coords)}
                    normc, normu = bc.norm(), bu.norm()
                    common = {'id': row['id'], 'group': row['group'], 'step': step, 'timestep': int(t[0]),
                        'side': n, 'tokens': n*n, 'density': (n/64)**2,
                        'bias_c_norm': float(normc), 'bias_u_norm': float(normu),
                        'bias_cosine': float((bc*bu).sum()/(normc*normu).clamp_min(1e-12)),
                        'difference_bias_norm': float(diff.norm()),
                        'cancellation_vs_u': float(diff.norm()/normu.clamp_min(1e-8)),
                        'difference_bias_rms': float(diff.square().mean().sqrt()),
                        'bias_c_rms': float(bc.square().mean().sqrt()), 'bias_u_rms': float(bu.square().mean().sqrt())}
                    reconstruction_error=oracle-g
                    restored_bias=recover(diff,coords)
                    decomposition=candidates['matched']-g-reconstruction_error-restored_bias
                    common.update(restored_difference_bias_norm=float(restored_bias.norm()),
                                  oracle_reconstruction_norm=float(reconstruction_error.norm()),
                                  decomposition_residual_linf=float(decomposition.abs().max()))
                    for method, estimate in candidates.items():
                        stats = {key: float(value[0]) for key, value in field_metrics(g, estimate).items()}
                        stats.update(common, method=method,
                            cfg_noise_relative_error=float(3.5*(estimate-g).norm()/trace['epsilon_cfg'][step].float().norm().clamp_min(1e-8)))
                        metrics.append(stats)
        write_json(path, metrics)
        all_results.extend(metrics)
        print(f'E3 same-state {ri+1}/{len(rows)} {row["id"]}', flush=True)
    write_json(dest/'e3_same_state.json', all_results)
    if smoke:
        stamp(dest, 'e3_correctness', {'status': 'passed', 'checks': validation})
    stamp(dest, 'e3_same_state_complete', {'status': 'complete', 'samples': len(rows)})


def closed(name, smoke=False):
    root = setup()
    dest, rows = open_run(root, name, smoke)
    pipe = load_pipeline(root)
    # Balanced mechanism-study subset; keep the same samples for every method.
    selected = rows if smoke else [r for r in rows if r['group'] == 'coco'][:6]+[r for r in rows if r['group'] == 'diagnostic'][:6]
    for k, row in enumerate(selected):
        gpu_guard()
        sample = dest/'samples'/row['id']
        algebra_path=sample/'algebra_64_all.png'
        if not algebra_path.exists():
            with Capture(pipe,mode='algebra'):
                control=generate(pipe,row)
            decode(pipe,control).save(algebra_path)
        for mode in ['asym1', 'asym2', 'matched']:
            for n in [48, 32, 16]:
                path = sample/f'e3_{mode}_{n}.png'
                if not path.exists():
                    with Capture(pipe, mode=mode, side=n, sparse=True):
                        latent = generate(pipe, row)
                    assert torch.isfinite(latent).all()
                    decode(pipe, latent).save(path)
        if not smoke:
            for n in [40, 24]:
                path = sample/f'e3_asym2_{n}.png'
                if not path.exists():
                    with Capture(pipe, mode='asym2', side=n, sparse=True):
                        latent = generate(pipe, row)
                    decode(pipe, latent).save(path)
        print(f'E3 closed-loop {k+1}/{len(selected)}', flush=True)
    stamp(dest, 'e3_closed_complete', {'status': 'complete', 'samples': [r['id'] for r in selected]})


def benchmark(name):
    root = setup()
    dest, rows = open_run(root, name, False)
    if (dest/'performance.json').exists():
        return
    pipe = load_pipeline(root)
    adapter = SparseForward(pipe.transformer)
    selected = [rows[0], next(r for r in rows if r['group'] == 'diagnostic')]
    records = []
    methods = [('full', 64)]+[(m, n) for m in ['asym1', 'asym2', 'matched'] for n in [48, 32, 16]]+[('asym2', 40), ('asym2', 24)]
    # Deterministic rotation reduces systematic GPU clock/order confounding.
    methods = methods[5:]+methods[:5]
    for row in selected:
        gpu_guard()
        # Untimed numerical floor control: full support, but real C(batch=1)
        # plus UC(batch=2) scheduling and the same FP32 guidance formula.
        control_path=dest/'samples'/row['id']/'e3_matched_64.png'
        if not control_path.exists():
            with Capture(pipe,mode='matched',side=64,sparse=True):
                control=generate(pipe,row)
            decode(pipe,control).save(control_path)
        trace = torch.load(dest/'samples'/row['id']/'trajectory.pt', weights_only=True)
        text, mask = encode(pipe, row)
        x = trace['x_t'][9:10].cuda().repeat(2, 1, 1, 1)
        t = trace['timesteps'][9:10].cuda().expand(2)
        def elapsed(fn, repeats=12):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            values=[]
            for _ in range(repeats):
                start=time.perf_counter();fn();torch.cuda.synchronize();values.append((time.perf_counter()-start)*1000)
            return float(np.median(values))
        with torch.inference_mode():
            full_ms=elapsed(lambda: full(pipe,x,text,t,mask))
            c_ms=elapsed(lambda: full(pipe,x[1:],text[1:],t[1:],mask[1:]))
            parts={}
            for n in [48,40,32,24,16]:
                u_ms=elapsed(lambda n=n: adapter.tokens(x[:1],text[:1],t[:1],mask[:1],n))
                uc_ms=elapsed(lambda n=n: adapter.tokens(x,text,t,mask,n))
                a,coords,_=adapter.tokens(x,text,t,mask,n)
                g=(a[1:,:,:16]-a[:1,:,:16]).float()
                recovery_ms=elapsed(lambda: unpatchify(recover(g,coords)))
                parts[n]={'full_batch2_ms':full_ms,'conditional_full_ms':c_ms,'sparse_u_ms':u_ms,
                          'sparse_uc_batch2_ms':uc_ms,'recovery_ms':recovery_ms}
        for method,n in methods:
            def denoise():
                if method=='full':
                    prediction=full(pipe,x,text,t,mask)
                    u,c=prediction[:1,:4],prediction[1:,:4]
                    return u+4.5*(c-u)
                c=full(pipe,x[1:],text[1:],t[1:],mask[1:])[:,:4].float()
                if method=='matched':
                    tokens,coords,_=adapter.tokens(x,text,t,mask,n)
                    u,cs=tokens[:,:,:16].float().chunk(2)
                    g=unpatchify(recover(cs-u,coords))
                else:
                    tokens,coords,idx=adapter.tokens(x[:1],text[:1],t[:1],mask[:1],n)
                    u=tokens[:,:,:16].float()
                    g=c-unpatchify(recover(u,coords)) if method=='asym1' else unpatchify(recover(patchify(c)[:,idx]-u,coords))
                return (c+3.5*g).half()
            with torch.inference_mode():denoiser_ms=elapsed(denoise)
            timings=[]
            with Capture(pipe,mode=method,side=n,sparse=True) if method!='full' else torch.inference_mode():
                for _ in range(2):
                    generate(pipe,row,'pil')
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                for _ in range(5):
                    start=time.perf_counter();generate(pipe,row,'pil');torch.cuda.synchronize();timings.append(time.perf_counter()-start)
                peak=torch.cuda.max_memory_allocated()/1024**3
            records.append({'id':row['id'],'method':method,'side':n,'tokens':n*n,
                'pipeline_seconds':timings,'median_seconds':float(np.median(timings)),
                'denoiser_ms':denoiser_ms,
                'peak_allocated_gib':peak,'components':parts.get(n,{'full_batch2_ms':full_ms}),
                'other_compute_processes':gpu_guard()})
            print(f'PERF {row["id"]} {method} {n} {np.median(timings):.3f}s',flush=True)
    stamp(dest,'performance',{'status':'complete','records':records,'warmup':2,'repetitions':5,
        'component_repetitions':12,'analysis_hooks':False,'exclusive_reservation':False,
        'attention_processors':sorted({type(p).__name__ for p in pipe.transformer.attn_processors.values()}),
        'sdpa_policy':'Same PyTorch automatic SDPA policy for all shapes; no xFormers or compilation.',
        'note':'No other compute process observed at guards; no GPU reservation or clock locking.'})


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--closed',action='store_true');p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    if a.benchmark:benchmark(a.run)
    elif a.closed:closed(a.run,a.smoke)
    else:run(a.run,a.smoke)
