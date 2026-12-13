"""Augmentations and the masked cross-/intra-modal InfoNCE objective (Eqs. 4-7)."""
import torch
import torch.nn.functional as F

from .models import MODALITIES


def augment(x, gen=None):
    B, T = x.shape
    scale = 1 + 0.1 * torch.randn(B, 1, generator=gen)
    noise = 0.05 * torch.randn(B, T, generator=gen)
    shift = torch.randint(0, max(1, int(0.1 * T)), (B,), generator=gen)
    idx = (torch.arange(T)[None] - shift[:, None]) % T
    return torch.gather(x * scale + noise, 1, idx)


def info_nce(u, w, tau=0.2):
    logits = u @ w.t() / tau
    return F.cross_entropy(logits, torch.arange(len(u)))


def sym(u, w, tau):
    return 0.5 * (info_nce(u, w, tau) + info_nce(w, u, tau))


def ssl_loss(model, batch, a, tau=0.2, lam=0.5, cross=True, intra=True, gen=None):
    """a: (4,) availability of this client (all windows of a client share one sensor set)."""
    avail = [m for m, am in zip(MODALITIES, a.tolist()) if am > 0]
    v1 = {m: augment(batch[m], gen) for m in avail}
    v2 = {m: augment(batch[m], gen) for m in avail}
    z1 = {m: F.normalize(model.proj[m](model.enc[m](v1[m])), dim=-1) for m in avail}
    z2 = {m: F.normalize(model.proj[m](model.enc[m](v2[m])), dim=-1) for m in avail} if intra else None
    Lx, Lo, npairs = 0.0, 0.0, 0
    if cross:
        for i, m in enumerate(avail):
            for n in avail[i + 1:]:
                Lx = Lx + sym(z1[m], z1[n], tau)
                npairs += 1
    if intra:
        for m in avail:
            Lo = Lo + sym(z1[m], z2[m], tau)
    denom = (npairs if cross else 0) + (lam * len(avail) if intra else 0)
    return (Lx + (lam * Lo if intra else 0)) / max(denom, 1e-8)
