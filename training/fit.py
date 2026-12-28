"""Native 16px pilot: update text cross-attention and the pixel head, not the whole network."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from diffusion import cosine_alphas_cumprod, ddim_sample, min_snr_weight, q_sample
from model import UNet


def adapt(name):
    return '.attn2.k.' in name or '.attn2.v.' in name or name.startswith(('out.', 'out_norm.'))


def load_net(base, patch=None):
    with torch.device('meta'):
        net = UNet(ctx_dim=384, ch=128, num_sources=2, dropout=0.0)
    with np.load(base, allow_pickle=False) as z:
        state = {k: torch.from_numpy(z[k]) for k in z.files}
    if patch is not None:
        with np.load(patch, allow_pickle=False) as z:
            if set(z.files) != {k for k in state if adapt(k)}:
                raise ValueError('Partial update does not match Mo attention + pixel head')
            state.update({k: torch.from_numpy(z[k]) for k in z.files})
    net.load_state_dict(state, strict=True, assign=True)
    for name, p in net.named_parameters():
        p.requires_grad_(adapt(name))
    return net


def save_patch(net, path):
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, **{k: p.detach().cpu().numpy() for k, p in net.named_parameters() if adapt(k)})
    tmp.replace(path)


def denoise_loss(net, x, t, target, ctx, mask, x0, ac, region=None):
    zeros = torch.zeros_like(t)
    v = net(x, t, ctx, mask, zeros, zeros).float()
    # Upweight the foreground, including the one-pixel boundary next to the transparent area.
    alpha = (x0[:, 3:] + 1) / 2
    rim = F.max_pool2d(alpha, 3, 1, 1) + F.max_pool2d(-alpha, 3, 1, 1)
    weights = 1 + alpha + rim
    if region is not None:
        weights = region.to(v.dtype)
    mse = ((v - target).square() * weights).sum((1, 2, 3)) / (4 * weights.sum((1, 2, 3)).clamp_min(1))
    return mse * min_snr_weight(t, ac)


@torch.no_grad()
def validate(net, data, ac, device, batch, smoke):
    """Use the same noised target and swap ONLY the description, not the reference image."""
    net.eval()
    gen = torch.Generator(device=device).manual_seed(787)
    ids = torch.where(data['holdout'])[0]
    ids = ids[:2] if smoke else ids
    gaps = {key: [] for key in ('zh_color', 'en_color', 'zh_material', 'en_material')}
    for idx in ids.split(batch):
        clean = data['images'][idx]
        # Compare all four unambiguous caption variants against the same noise.
        t = torch.randint(400, 900, (len(idx) // 2,), device=device, generator=gen).repeat_interleave(2)
        noise = torch.randn(clean[::2].shape, device=device, generator=gen).repeat_interleave(2, dim=0)
        x, target = q_sample(clean, t, noise, ac)
        for lang, key in enumerate(gaps):
            pair = []
            for row in (idx, data['swap'][idx]):
                ci = data['indices'][row, lang]
                pair.append(denoise_loss(net, x, t, target, data['ctx'][ci], data['mask'][ci], clean, ac))
            gaps[key].append(pair[1] - pair[0])
    gap = torch.cat([g for group in gaps.values() for g in group])
    if not torch.isfinite(gap).all():
        raise ValueError('Non-finite validation loss')
    net.train()
    return {'matched_lower_loss': (gap > 0).float().mean().item(), 'mean_margin': gap.mean().item(),
            'comparisons': int(gap.numel()),
            'by_prompt': {key: (torch.cat(parts) > 0).float().mean().item() for key, parts in gaps.items()}}


@torch.no_grad()
def panel(net, data, ac, device, out, smoke):
    """Generate at matched seeds and compare swapped outputs, not just denoising losses."""
    net.eval()
    gen = torch.Generator(device=device).manual_seed(934)
    rows = torch.where(data['holdout'])[0]
    if smoke:
        rows = rows[:2]
    ci = data['indices'][rows, 0]
    samples = []
    for idx in ci.split(16):
        samples.append(ddim_sample(net, data['ctx'][idx], data['mask'][idx], data['ctx'][:1], data['mask'][:1],
                                   16, 0, ac, steps=2 if smoke else 30, guidance=5.5, generator=gen, paired=True))
    pred = torch.cat(samples).clamp(-1, 1)
    target = data['images'][rows]
    opaque = pred[:, 3:] >= 0
    solid = target[:, 3:] > 0
    # Relative assignment of the two generated colors on the template's changing pixels.
    # This is a spatial proxy, not an object recognizer. Penalize ties instead of dropping them.
    ref_diff = target[::2, :3] - target[1::2, :3]
    rgb = (pred[:, :3] + 1) * opaque
    dot = ((rgb[::2] - rgb[1::2]) * ref_diff).sum((1, 2, 3))
    iou = (opaque & solid).sum((1, 2, 3)) / (opaque | solid).sum((1, 2, 3)).clamp(min=1)
    score = {'pairs': dot.numel(), 'matched_pairs': int((dot > 0).sum()), 'ties': int((dot == 0).sum()),
             'silhouette_iou': iou.mean().item(), 'empty': int((~opaque.flatten(1).any(1)).sum())}
    images = torch.cat([target, pred], -1)
    images = ((images + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    images[..., 3] = np.where(images[..., 3] >= 128, 255, 0)
    images[images[..., 3] == 0] = 0
    # Adjacent rows swap parts; the four columns are separate held-out color pairs.
    cols = 1 if smoke else 4
    grid = np.concatenate(np.split(images, cols), axis=2).reshape(-1, 32*cols, 4)
    im = Image.fromarray(grid)
    im.resize((im.width*10, im.height*10), Image.Resampling.NEAREST).save(out)
    net.train()
    return ci.tolist(), score


def run(work, out, steps=600, batch=24, smoke=False, objective='baseline'):
    if objective not in ('baseline', 'paired'):
        raise ValueError('Unknown objective')
    paired = objective == 'paired'
    if smoke:
        steps, batch = 1, 2
    elif not torch.cuda.is_available():
        raise RuntimeError('GPU required for a pilot; --smoke is for a one-step CPU test only')
    if steps < 1 or steps > 3000 or batch < 2 or batch % 2:
        raise ValueError('Use 1..3000 steps and a positive even batch size')
    device = torch.device('cpu' if smoke else 'cuda')
    torch.manual_seed(457)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(work / 'pairs.npz', allow_pickle=False) as z:
        data = {k: torch.from_numpy(z[k]).to(device) for k in z.files if k != 'captions'}
        prompts = z['captions'].tolist()
    data['ctx'] = data['ctx'].float()
    data['images'] = data['images'].permute(0, 3, 1, 2).float() / 127.5 - 1
    idx_pool = torch.where(~data['holdout'])[0]
    if not torch.equal(data['swap'], torch.arange(len(data['images']), device=device) ^ 1):
        raise ValueError('Paired dataset must put the reversed sample immediately after each original')
    if not torch.equal(data['holdout'], data['holdout'][data['swap']]):
        raise ValueError('Swapped pairs must share one split')
    net = load_net(work / 'mo.npz').to(device)
    if paired:
        for name, param in net.named_parameters():
            if name.startswith(('out.', 'out_norm.')):
                param.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    print('device', device, 'trainable', sum(p.numel() for p in params), 'train', len(idx_pool), flush=True)
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.01)
    ac = cosine_alphas_cumprod().to(device)
    report = {'smoke': smoke, 'steps': steps, 'batch': batch, 'objective': objective, 'before': validate(net, data, ac, device, batch, smoke)}
    shown, report['before']['samples'] = panel(net, data, ac, device, out / 'before.png', smoke)
    report['captions'] = [prompts[i] for i in shown]
    print('baseline', report['before'], flush=True)
    started = time.monotonic()
    for step in range(1, steps + 1):
        # Same time and noise in each pair. Color assignments are reversed, geometry is identical.
        half = batch // 2
        idx = idx_pool[torch.randint(len(idx_pool), (half,), device=device)]
        idx = torch.cat([idx, data['swap'][idx]])
        clean = data['images'][idx]
        t = torch.randint(0, 1000, (half,), device=device).repeat(2)
        noise = torch.randn_like(clean[:half]).repeat(2, 1, 1, 1)
        noisy, target = q_sample(clean, t, noise, ac)
        phrase = torch.randint(4 if paired else data['indices'].shape[1], (half,), device=device).repeat(2)
        ci = data['indices'][idx, phrase]
        cond = torch.rand(half, device=device).repeat(2) >= 0.1
        used_ci = ci.masked_fill(~cond, 0)
        opt.param_groups[0]['lr'] = 2e-5 * min(1, step/min(50, steps)) * (0.6 + 0.4*math.cos(math.pi*(step-1)/steps))
        opt.zero_grad(set_to_none=True)
        loss = denoise_loss(net, noisy, t, target, data['ctx'][used_ci], data['mask'][used_ci], clean, ac).mean()
        if paired:
            wrong = data['indices'][data['swap'][idx], phrase]
            sel = cond & (ci != wrong)
            if sel.any():
                # Use heavier noise for the preference term so the image alone cannot reveal the colors.
                rank_t = torch.randint(450, 950, (half,), device=device).repeat(2)[sel]
                rank_noisy, rank_target = q_sample(clean[sel], rank_t, noise[sel], ac)
                changed = (clean[sel, :3] != data['images'][data['swap'][idx[sel]], :3]).any(1, keepdim=True)
                matched, swapped = [denoise_loss(net, rank_noisy, rank_t, rank_target, data['ctx'][j[sel]],
                                                data['mask'][j[sel]], clean[sel], ac, region=changed)
                                    for j in (ci, wrong)]
                loss = loss + 0.01 * F.softplus((matched - swapped) / 0.01).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1., error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps:
            print(f'{step}/{steps} loss={loss.item():.5g} elapsed={time.monotonic()-started:.1f}s', flush=True)
        if step % 200 == 0 or step == steps:
            save_patch(net, out / 'patch.npz')
    report['after'] = validate(net, data, ac, device, batch, smoke)
    _, report['after']['samples'] = panel(net, data, ac, device, out / 'after.png', smoke)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print('final', report['after'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--objective', choices=('baseline', 'paired'), default='baseline')
    run(**vars(parser.parse_args()))
