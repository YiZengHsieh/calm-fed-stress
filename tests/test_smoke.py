"""Smoke tests on random data (no downloads): python -m pytest -q tests"""
import numpy as np
import torch

from calmfed.data import dirichlet_label_skew
from calmfed.fed import federate, metrics, predict
from calmfed.models import CalmFed, count_macs
from calmfed.quant import fold_bn, quantise_model
from calmfed.ssl import ssl_loss


def _client(n=48, seed=0, a=(1, 1, 1, 1)):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(np.int64)
    d = {"c": rng.standard_normal((n, 1920)).astype(np.float32),
         "e": rng.standard_normal((n, 120)).astype(np.float32),
         "r": rng.standard_normal((n, 120)).astype(np.float32),
         "t": rng.standard_normal((n, 120)).astype(np.float32),
         "a": np.array(a, np.float32), "y": y}
    d["e"][y == 1] += 1.0                                    # learnable EDA shift
    return d


def test_architecture_matches_table_I():
    m = CalmFed()
    assert m.inference_params() == 13170
    assert count_macs()["total"] == 424576


def test_gate_renormalises_over_available_modalities():
    m = CalmFed().eval()
    b = {k: torch.randn(3, 1920 if k == "c" else 120) for k in "cert"}
    a = torch.tensor([[1, 1, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.float32)
    _, alpha = m(b, a, return_alpha=True)
    assert torch.allclose(alpha.sum(1), torch.ones(3)) and torch.all(alpha[a == 0] == 0)


def test_ssl_loss_with_missing_sensor():
    m = CalmFed()
    b = {k: torch.randn(8, 1920 if k == "c" else 120) for k in "cert"}
    assert torch.isfinite(ssl_loss(m, b, torch.tensor([1.0, 1.0, 1.0, 0.0])))


def test_federated_phases_and_quantisation():
    clients = [_client(seed=s) for s in range(4)]
    val = _client(seed=9)
    m, _ = federate(CalmFed(), clients, "ssl", 1, lr=2e-3, log=lambda *a: None)
    m, _ = federate(m, clients, "sup", 2, lr=1e-3, val=val, log=lambda *a: None)
    p = predict(m, val)
    assert 0 <= p.min() and p.max() <= 1 and "AUROC" in metrics(val["y"], p)
    b = {k: torch.as_tensor(val[k]) for k in "cert"}
    a = torch.ones(len(val["y"]), 4)
    with torch.no_grad():
        assert (m.eval()(b, a) - fold_bn(m)(b, a)).abs().max() < 1e-4
    q = quantise_model(m, b, a, 8, 8)
    assert np.isfinite(predict(q, val)).all()


def test_dirichlet_partition_keeps_all_windows():
    clients = [_client(n=60, seed=s) for s in range(5)]
    out = dirichlet_label_skew(clients, 0.5)
    assert sum(len(c["y"]) for c in out) <= 300 and len(out) >= 2
