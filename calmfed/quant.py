"""BN folding and post-training b-bit quantisation (Sec. III-E), simulated in floating point."""
import copy

import numpy as np
import torch
import torch.nn as nn


def fold_bn(model):
    """Return a copy in which every Conv1d-BN pair is replaced by an equivalent biased Conv1d."""
    m = copy.deepcopy(model).eval()
    for enc in m.enc.values():
        for i, blk in enumerate(enc.net):
            conv, bn = blk[0], blk[1]
            std = torch.sqrt(bn.running_var + bn.eps)
            new = nn.Conv1d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                            conv.padding, bias=True)
            new.weight.data = conv.weight.data * (bn.weight / std)[:, None, None]
            new.bias.data = bn.bias - bn.weight * bn.running_mean / std
            enc.net[i] = nn.Sequential(new, nn.Identity(), blk[2])
    return m


def quantise_weights(model, bits=8):
    """Per-output-channel symmetric quantisation, Eq. (12)."""
    m = copy.deepcopy(model)
    Q = 2 ** (bits - 1) - 1
    for mod in m.modules():
        if isinstance(mod, (nn.Conv1d, nn.Linear)):
            w = mod.weight.data
            s = w.abs().flatten(1).max(1).values.clamp_min(1e-12) / Q
            shape = (-1,) + (1,) * (w.dim() - 1)
            mod.weight.data = torch.clamp(torch.round(w / s.view(shape)), -Q, Q) * s.view(shape)
    return m


class ActQuant(nn.Module):
    """Per-tensor asymmetric activation fake-quantiser with calibrated range."""

    def __init__(self, bits=8):
        super().__init__()
        self.bits, self.lo, self.hi, self.calib = bits, None, None, True

    def forward(self, x):
        if self.calib:
            lo, hi = x.min().item(), x.max().item()
            self.lo = lo if self.lo is None else min(self.lo, lo)
            self.hi = hi if self.hi is None else max(self.hi, hi)
            return x
        n = 2 ** self.bits - 1
        s = max(self.hi - self.lo, 1e-12) / n
        return torch.clamp(torch.round((x - self.lo) / s), 0, n) * s + self.lo


def quantise_model(model, calib_batch, calib_a, wbits=8, abits=8):
    m = quantise_weights(fold_bn(model), wbits)
    aqs = []
    for enc in m.enc.values():
        for i, blk in enumerate(enc.net):
            aq = ActQuant(abits)
            enc.net[i] = nn.Sequential(*blk, aq)
            aqs.append(aq)
    m.eval()
    with torch.no_grad():
        m(calib_batch, calib_a)
    for aq in aqs:
        aq.calib = False
    return m


@torch.no_grad()
def fused_embedding_sqnr(ref, q, batch, a):
    h_ref, _ = ref.eval().fuse(ref.embed(batch), a)
    h_q, _ = q.eval().fuse(q.embed(batch), a)
    return float(10 * np.log10((h_ref ** 2).sum() / ((h_ref - h_q) ** 2).sum().clamp_min(1e-20)))


def max_fold_deviation(model, batch, a):
    with torch.no_grad():
        return float((model.eval()(batch, a) - fold_bn(model)(batch, a)).abs().max())
