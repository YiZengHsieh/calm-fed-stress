"""FedAvg/FedProx simulation (Eqs. 8-10) for Phase I (SSL) and Phase II (supervised)."""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from .models import MODALITIES
from .ssl import augment, ssl_loss


def to_t(client, idx=None):
    sl = slice(None) if idx is None else idx
    return {m: torch.as_tensor(client[m][sl]) for m in MODALITIES}


def _prox(model, ref, mu):
    if mu <= 0:
        return 0.0
    return 0.5 * mu * sum(((p - q.detach()) ** 2).sum() for p, q in zip(model.parameters(), ref.parameters()))


def local_update(global_model, client, phase, lr, mu=0.01, epochs=1, bs=64, gen=None,
                 trainable="all", ssl_kw=None, p_drop=0.2, class_w=(1.0, 2.0)):
    model = copy.deepcopy(global_model)
    model.train()
    if trainable == "head":
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(("gate", "head"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    n = len(client["c"])
    a_client = torch.as_tensor(client["a"]).float()
    w = torch.tensor(class_w)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            if len(b) < 4:
                continue
            batch = to_t(client, b.numpy())
            if phase == "ssl":
                loss = ssl_loss(model, batch, a_client, gen=gen, **(ssl_kw or {}))
            else:
                batch = {m: augment(x, gen) for m, x in batch.items()}
                a = a_client.expand(len(b), 4).clone()
                if p_drop > 0:
                    a = a * (torch.rand(len(b), 4, generator=gen) >= p_drop).float()
                    empty = a.sum(1) == 0
                    a[empty] = a_client  # keep at least the available set
                y = torch.as_tensor(client["y"][b.numpy()])
                loss = F.cross_entropy(model(batch, a), y, weight=w)
            loss = loss + _prox(model, global_model, mu)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.state_dict(), n


def aggregate(states, sizes):
    tot = float(sum(sizes))
    out = {}
    for k in states[0]:
        if states[0][k].dtype in (torch.long, torch.int64):
            out[k] = states[0][k].clone()
        else:
            out[k] = sum(s[k] * (n / tot) for s, n in zip(states, sizes))
    return out


@torch.no_grad()
def predict(model, data, a=None, bs=512):
    model.eval()
    ps = []
    n = len(data["c"])
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        batch = {m: torch.as_tensor(data[m][sl]) for m in MODALITIES}
        aa = torch.as_tensor(data["a"][sl] if a is None else np.tile(a, (len(batch["c"]), 1))).float()
        ps.append(torch.softmax(model(batch, aa), -1)[:, 1])
    return torch.cat(ps).numpy()


def metrics(y, p):
    yh = (p >= 0.5).astype(int)
    se = ((yh == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)
    sp = ((yh == 0) & (y == 0)).sum() / max((y == 0).sum(), 1)
    return {"Acc": float((yh == y).mean()), "BAcc": float((se + sp) / 2),
            "F1": float(f1_score(y, yh, average="macro")),
            "AUROC": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")}


def federate(model, clients, phase, rounds, lr, mu=0.01, q=0.5, seed=0, val=None, log=print,
             curve_test=None, **kw):
    """Run `rounds` of FedProx (mu=0: FedAvg). Phase II keeps the best validation-AUROC model."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    best, best_auc, curve = copy.deepcopy(model.state_dict()), -1, []
    K = len(clients)
    for t in range(rounds):
        S = rng.choice(K, math.ceil(q * K), replace=False)
        states, sizes = [], []
        for k in S:
            st, n = local_update(model, clients[k], phase, lr, mu, gen=gen, **kw)
            states.append(st); sizes.append(n)
        model.load_state_dict(aggregate(states, sizes))
        if phase == "sup" and val is not None:
            auc = metrics(val["y"], predict(model, val))["AUROC"]
            if auc > best_auc:
                best_auc, best = auc, copy.deepcopy(model.state_dict())
            if curve_test is not None and (t + 1) % 2 == 0:
                curve.append((t + 1, metrics(curve_test["y"], predict(model, curve_test))["AUROC"]))
        if (t + 1) % 10 == 0:
            log(f"    {phase} round {t + 1}/{rounds}" + (f" val AUROC best {best_auc:.3f}" if phase == "sup" else ""))
    if phase == "sup" and val is not None:
        model.load_state_dict(best)
    return model, curve
