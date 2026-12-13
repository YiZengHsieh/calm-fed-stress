"""Per-modality 1-D CNN encoders, masked attention-gated fusion and classifier (Table I, Eqs. 1-3)."""
import torch
import torch.nn as nn

MODALITIES = ("c", "e", "r", "t")   # cardiac pulse, EDA, respiration/PDR, skin temperature


def block(cin, cout, k, s):
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, padding=k // 2, bias=False),
                         nn.BatchNorm1d(cout), nn.ReLU())


class CardiacEncoder(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.net = nn.Sequential(block(1, 8, 7, 4), block(8, 16, 5, 4), block(16, 24, 5, 2),
                                 block(24, d, 3, 2))

    def forward(self, x):
        return self.net(x[:, None]).mean(-1)


class SlowEncoder(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.net = nn.Sequential(block(1, 8, 5, 2), block(8, 16, 5, 2), block(16, d, 3, 2))

    def forward(self, x):
        return self.net(x[:, None]).mean(-1)


class CalmFed(nn.Module):
    """fusion: 'gated' (proposed), 'mean' (late-style) or 'concat'."""

    def __init__(self, d=32, fusion="gated", proj=True):
        super().__init__()
        self.fusion = fusion
        self.enc = nn.ModuleDict({"c": CardiacEncoder(d), "e": SlowEncoder(d),
                                  "r": SlowEncoder(d), "t": SlowEncoder(d)})
        self.gate = nn.Sequential(nn.Linear(d, 16), nn.Tanh(), nn.Linear(16, 1, bias=False))
        din = 4 * d if fusion == "concat" else d
        self.head = nn.Sequential(nn.Linear(din, 16), nn.ReLU(), nn.Linear(16, 2))
        self.proj = nn.ModuleDict({m: nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
                                   for m in MODALITIES}) if proj else None

    def embed(self, batch):
        return {m: self.enc[m](batch[m]) for m in MODALITIES}

    def fuse(self, H, a):
        Hs = torch.stack([H[m] for m in MODALITIES], 1)               # (B, 4, d)
        if self.fusion == "concat":
            return (Hs * a[..., None]).flatten(1), None
        if self.fusion == "mean":
            w = a / a.sum(1, keepdim=True).clamp_min(1)
        else:
            s = self.gate(Hs).squeeze(-1)                            # Eq. (1)
            s = s.masked_fill(a == 0, float("-inf"))
            w = torch.softmax(s, 1)                                  # Eq. (2)
        return (w[..., None] * Hs).sum(1), w

    def forward(self, batch, a, return_alpha=False):
        h, alpha = self.fuse(self.embed(batch), a)
        logits = self.head(h)                                        # Eq. (3), softmax in the loss
        return (logits, alpha) if return_alpha else logits

    def inference_params(self):
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("proj"))


def count_macs(Tc=1920, Ts=120, d=32):
    """Eq. (15): MACs of conv layers for one window, plus gate and head."""
    def conv_chain(T, spec):
        macs = 0
        for cin, cout, k, s in spec:
            T = (T + 2 * (k // 2) - k) // s + 1
            macs += T * cout * cin * k
        return macs
    mc = conv_chain(Tc, [(1, 8, 7, 4), (8, 16, 5, 4), (16, 24, 5, 2), (24, d, 3, 2)])
    ms = conv_chain(Ts, [(1, 8, 5, 2), (8, 16, 5, 2), (16, d, 3, 2)])
    gate = 4 * (d * 16 + 16)
    head = d * 16 + 16 * 2
    return {"cardiac": mc, "slow_each": ms, "gate": gate, "head": head, "total": mc + 3 * ms + gate + head}
