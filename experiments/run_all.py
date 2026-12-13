"""Run the CALM-Fed experiments of Sec. IV and write CSVs to results/.

    python experiments/run_all.py                 # paper protocol (30 + 30 rounds)
    python experiments/run_all.py --rounds 20     # shorter run
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from calmfed import data as D                                       # noqa: E402
from calmfed.energy import inference_cost, upload_bits              # noqa: E402
from calmfed.features import FEATURES, classifiers, feature_matrix  # noqa: E402
from calmfed.fed import federate, metrics, predict                  # noqa: E402
from calmfed.models import MODALITIES, CalmFed, count_macs          # noqa: E402
from calmfed.quant import fused_embedding_sqnr, max_fold_deviation, quantise_model  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.environ.get("CALMFED_OUT", os.path.join(ROOT, "results"))
TEST = ["S04", "S12", "S13", "S18", "S19", "S22", "S27", "S28", "S33", "S35"]


def log(*a):
    print(*a, flush=True)


def split(clients, seed=0):
    rest = sorted(k for k in clients if k not in TEST)
    rng = np.random.default_rng(seed)
    val = sorted(rng.choice(rest, 4, replace=False).tolist())
    train = [k for k in rest if k not in val]
    return train, val


def load_encoders(dst, src):
    dst.enc.load_state_dict(src.enc.state_dict())
    return dst


def central_cnn(train, val, epochs, seed=0, bs=64, lr=1e-3):
    seed = int(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    m = CalmFed()
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    if np.ndim(train["a"]) == 1:
        train = dict(train, a=np.tile(train["a"], (len(train["y"]), 1)))
    n, best, best_auc = len(train["y"]), None, -1
    from calmfed.ssl import augment
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            b = perm[i:i + bs].numpy()
            batch = {k: augment(torch.as_tensor(train[k][b]), gen) for k in MODALITIES}
            a = torch.as_tensor(train["a"][b]) * (torch.rand(len(b), 4, generator=gen) >= 0.2).float()
            a[a.sum(1) == 0] = 1
            loss = F.cross_entropy(m(batch, a), torch.as_tensor(train["y"][b]), weight=torch.tensor([1.0, 2.0]))
            opt.zero_grad(); loss.backward(); opt.step()
        auc = metrics(val["y"], predict(m, val))["AUROC"]
        if auc > best_auc:
            best_auc, best = auc, copy.deepcopy(m.state_dict())
    m.load_state_dict(best)
    return m


@torch.no_grad()
def embeddings(model, d):
    model.eval()
    out = []
    for i in range(0, len(d["y"]), 512):
        b = {m: torch.as_tensor(d[m][i:i + 512]) for m in MODALITIES}
        H = model.embed(b)
        out.append(torch.cat([H[m] for m in MODALITIES], 1))
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=1, help="Phase-II seeds for Table IV")
    ap.add_argument("--skip-extra", action="store_true", help="skip non-IID / label-efficiency sweeps")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(2)
    t0 = time.time()
    R = a.rounds
    sp = D.load_stress_predict(os.path.join(a.data, "stress-predict"))
    tr_ids, va_ids = split(sp)
    tr_c = [sp[k] for k in tr_ids]
    val, test = D.concat([sp[k] for k in va_ids]), D.concat([sp[k] for k in TEST])
    meta = {"subjects": len(sp), "windows": int(sum(len(c["y"]) for c in sp.values())),
            "stress_fraction": float(np.mean(np.concatenate([c["y"] for c in sp.values()]))),
            "train": tr_ids, "val": va_ids, "test": TEST, "test_windows": int(len(test["y"])), "rounds": R}
    log(json.dumps(meta))
    # unlabelled SSL clients: train+val Stress-Predict, WESAD S7 excerpt, NeuroKit2 recordings
    ssl_clients = tr_c + [sp[k] for k in va_ids]
    wpath = os.path.join(a.data, "wesad", "S7_respiban_500K.txt")
    if os.path.exists(wpath):
        ssl_clients.append(D.load_wesad_s7(wpath))
    try:
        ssl_clients += D.load_neurokit()
    except Exception as e:  # pragma: no cover
        log("NeuroKit2 data unavailable:", e)
    meta["ssl_clients"] = len(ssl_clients)
    rows = []

    # --- 1-11 handcrafted features, central
    log("== handcrafted features")
    pool_tr = D.concat(tr_c + [sp[k] for k in va_ids])
    fcache = os.path.join(OUT, "cache_features.npz")
    if os.path.exists(fcache):
        z = np.load(fcache)
        Ftr, Fte = z["tr"], z["te"]
    else:
        Ftr, Fte = feature_matrix(pool_tr), feature_matrix(test)
        np.savez(fcache, tr=Ftr, te=Fte)
    med = np.nanmedian(Ftr, 0)
    Ftr, Fte = np.where(np.isnan(Ftr), med, Ftr), np.where(np.isnan(Fte), med, Fte)
    for name, clf in classifiers().items():
        clf.fit(Ftr, pool_tr["y"])
        rows.append({"Method": name, "Setting": "central", **metrics(test["y"], clf.predict_proba(Fte)[:, 1])})
    log(pd.DataFrame(rows).tail(11).to_string())

    # --- 12 central CNN, 13 local only
    log("== central CNN and local-only")
    cen = central_cnn(D.concat(tr_c), val, epochs=max(2, min(15, R // 2)))
    rows.append({"Method": "1-D CNN, gated fusion", "Setting": "central", **metrics(test["y"], predict(cen, test))})
    rng = np.random.default_rng(0)
    loc = [metrics(test["y"], predict(central_cnn(tr_c[k], val, epochs=max(2, min(10, R // 3)), seed=k), test))
           for k in rng.choice(len(tr_c), 8, replace=False)]
    rows.append({"Method": "1-D CNN, local only (mean of 8)", "Setting": "local",
                 **{k: float(np.mean([r[k] for r in loc])) for k in loc[0]}})

    # --- Phase I variants
    def pretrain(cross, intra, mu, tag):
        log(f"== Phase I: {tag}")
        torch.manual_seed(0)
        m, _ = federate(CalmFed(), ssl_clients, "ssl", R, lr=2e-3, mu=mu, seed=0, log=log,
                        ssl_kw={"cross": cross, "intra": intra})
        torch.save(m.state_dict(), os.path.join(OUT, f"ssl_{tag}.pt"))
        return m
    ssl_calm = pretrain(True, True, 0.01, "calm")
    ssl_simclr = pretrain(False, True, 0.0, "simclr")
    ssl_cross = pretrain(True, False, 0.01, "cross")

    def phase2(init, mu=0.01, fusion="gated", trainable="all", lr=1e-3, seed=0, clients=None, curve=False):
        torch.manual_seed(seed)
        m = CalmFed(fusion=fusion)
        if init is not None:
            load_encoders(m, init)
        m, c = federate(m, clients or tr_c, "sup", R, lr=lr, mu=mu, seed=seed, val=val, log=log,
                        trainable=trainable, curve_test=test if curve else None)
        return m, c

    log("== Phase II")
    variants = [("FedAvg", None, 0.0, "gated", "all", 1e-3),
                ("FedProx", None, 0.01, "gated", "all", 1e-3),
                ("FedAvg + SimCLR-FL", ssl_simclr, 0.0, "gated", "all", 1e-3),
                ("FedProx + cross-modal only", ssl_cross, 0.01, "gated", "all", 1e-3),
                ("CALM-Fed, concat fusion", ssl_calm, 0.01, "concat", "all", 1e-3),
                ("CALM-Fed, mean fusion", ssl_calm, 0.01, "mean", "all", 1e-3),
                ("CALM-Fed, frozen encoder", ssl_calm, 0.01, "gated", "head", 3e-3),
                ("CALM-Fed (proposed, full FT)", ssl_calm, 0.01, "gated", "all", 1e-3)]
    models, curves = {}, {}
    for name, init, mu, fusion, trainable, lr in variants:
        log(f"  {name}")
        m, c = phase2(init, mu, fusion, trainable, lr, curve=name in ("FedAvg", "FedAvg + SimCLR-FL",
                                                                       "CALM-Fed (proposed, full FT)"))
        models[name], curves[name] = m, c
        rows.append({"Method": name, "Setting": "FL", **metrics(test["y"], predict(m, test))})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "table3_comparison.csv"), index=False)
    pd.DataFrame([{"method": k, "round": r, "test_AUROC": v} for k, c in curves.items() for r, v in c]) \
        .to_csv(os.path.join(OUT, "fig4_auroc_vs_round.csv"), index=False)
    calm = models["CALM-Fed (proposed, full FT)"]
    torch.save(calm.state_dict(), os.path.join(OUT, "calmfed_final.pt"))

    # --- seeds (Table IV)
    if a.seeds > 1:
        log("== seeds")
        srows = []
        for name, init, mu in [("FedAvg", None, 0.0), ("FedProx", None, 0.01),
                               ("FedAvg + SimCLR-FL", ssl_simclr, 0.0), ("CALM-Fed", ssl_calm, 0.01)]:
            res = [metrics(test["y"], predict(phase2(init, mu, seed=s)[0], test)) for s in range(a.seeds)]
            srows.append({"Method": name, **{f"{k} mean": float(np.mean([r[k] for r in res])) for k in res[0]},
                          **{f"{k} std": float(np.std([r[k] for r in res])) for k in res[0]}})
        pd.DataFrame(srows).to_csv(os.path.join(OUT, "table4_seeds.csv"), index=False)

    # --- linear probes on frozen encoders
    log("== linear probes")
    Etr_src = D.concat(tr_c)
    prow = []
    for tag, enc in [("random encoders", CalmFed()), ("SimCLR-FL", ssl_simclr),
                     ("cross-modal only", ssl_cross), ("CALM-Fed SSL", ssl_calm)]:
        lr_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        lr_.fit(embeddings(enc, Etr_src), Etr_src["y"])
        prow.append({"Encoder": tag, **metrics(test["y"], lr_.predict_proba(embeddings(enc, test))[:, 1])})
    pd.DataFrame(prow).to_csv(os.path.join(OUT, "table_linear_probe.csv"), index=False)

    # --- test-time modality ablation
    log("== modality ablation")
    arow = []
    names = {"c": "PPG", "e": "EDA", "r": "PDR", "t": "TEMP"}
    for subset in ["cert", "cer", "ce", "c", "e", "er", "ct", "crt", "ert", "t", "r"]:
        mask = np.array([m in subset for m in MODALITIES], np.float32)
        p, alpha = None, None
        res = metrics(test["y"], predict(calm, test, a=mask))
        arow.append({"Modalities": "+".join(names[m] for m in subset), **res})
    pd.DataFrame(arow).to_csv(os.path.join(OUT, "table_modality_ablation.csv"), index=False)
    # mean gate weights on the test set
    with torch.no_grad():
        b = {m: torch.as_tensor(test[m]) for m in MODALITIES}
        _, alpha = calm.eval()(b, torch.ones(len(test["y"]), 4), return_alpha=True)
    meta["mean_gate_weights"] = {names[m]: float(v) for m, v in zip(MODALITIES, alpha.mean(0))}

    # --- quantisation
    log("== quantisation")
    calib_idx = np.random.default_rng(0).choice(len(Etr_src["y"]), 200, replace=False)
    cb = {m: torch.as_tensor(Etr_src[m][calib_idx]) for m in MODALITIES}
    ca = torch.ones(200, 4)
    tb = {m: torch.as_tensor(test[m]) for m in MODALITIES}
    ta = torch.ones(len(test["y"]), 4)
    qrow = [{"Weights/activations": "fp32", **metrics(test["y"], predict(calm, test)), "SQNR_h_dB": float("inf"),
             "model_kB": calm.inference_params() * 4 / 1024}]
    for wb, ab in [(8, 8), (6, 8), (4, 8), (8, 6), (4, 4)]:
        qm = quantise_model(calm, cb, ca, wb, ab)
        qrow.append({"Weights/activations": f"int{wb}/int{ab}", **metrics(test["y"], predict(qm, test)),
                     "SQNR_h_dB": fused_embedding_sqnr(calm, qm, tb, ta),
                     "model_kB": calm.inference_params() * wb / 8 / 1024})
    pd.DataFrame(qrow).to_csv(os.path.join(OUT, "table_quantisation.csv"), index=False)
    meta["bn_fold_max_deviation"] = max_fold_deviation(calm, cb, ca)

    # --- complexity / energy (ESTIMATES)
    macs = count_macs()
    erow = [{"quantity": k, "value": v} for k, v in macs.items()]
    erow += [{"quantity": k, "value": v} for k, v in inference_cost(macs["total"]).items()]
    erow += [{"quantity": "inference_params", "value": calm.inference_params()},
             {"quantity": "upload_bits_full_int8", "value": upload_bits(sum(p.numel() for p in calm.parameters()))},
             {"quantity": "upload_bits_gate_head_int8",
              "value": upload_bits(sum(p.numel() for n, p in calm.named_parameters() if n.startswith(("gate", "head"))))}]
    pd.DataFrame(erow).to_csv(os.path.join(OUT, "table_complexity_energy_ESTIMATES.csv"), index=False)

    if not a.skip_extra:
        # --- non-IID severity (Dirichlet label skew)
        log("== Dirichlet label skew")
        nrow = []
        for alpha_ in (0.1, 0.5, 5.0):
            cl = D.dirichlet_label_skew(tr_c, alpha_, seed=0)
            for name, init, mu in [("FedAvg", None, 0.0), ("CALM-Fed", ssl_calm, 0.01)]:
                m, _ = phase2(init, mu, clients=cl)
                nrow.append({"alpha": alpha_, "Method": name, **metrics(test["y"], predict(m, test))})
        pd.DataFrame(nrow).to_csv(os.path.join(OUT, "table_noniid.csv"), index=False)
        # --- label efficiency
        log("== label efficiency")
        lrow = []
        for n_lab in (1, 3, 6, 12):
            sub = [tr_c[i] for i in np.random.default_rng(1).choice(len(tr_c), n_lab, replace=False)]
            for name, init, mu in [("FedAvg", None, 0.0), ("CALM-Fed", ssl_calm, 0.01)]:
                m, _ = phase2(init, mu, clients=sub)
                lrow.append({"labelled_clients": n_lab, "Method": name, **metrics(test["y"], predict(m, test))})
        pd.DataFrame(lrow).to_csv(os.path.join(OUT, "table_label_efficiency.csv"), index=False)

    # --- NeuroKit2 proxy task (sanity check only, confounded by recording identity)
    log("== NeuroKit2 proxy")
    try:
        ptr, pte = D.neurokit_proxy()
        ptr, pte = D.concat(ptr), D.concat(pte)
        prox = []
        for tag, init in [("scratch", None), ("CALM-Fed SSL init", ssl_calm)]:
            m = CalmFed()
            if init is not None:
                load_encoders(m, init)
            m = central_cnn_proxy(m, ptr, epochs=15)
            prox.append({"Init": tag, **metrics(pte["y"], predict(m, pte))})
        pd.DataFrame(prox).to_csv(os.path.join(OUT, "table_neurokit_proxy.csv"), index=False)
    except Exception as e:  # pragma: no cover
        log("proxy skipped:", e)

    meta["minutes"] = (time.time() - t0) / 60
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=1)
    log(pd.DataFrame(rows).to_string())
    log("done")


def central_cnn_proxy(m, train, epochs=15, bs=32, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train["y"])
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs].numpy()
            if len(b) < 2:
                continue
            batch = {k: torch.as_tensor(train[k][b]) for k in MODALITIES}
            loss = F.cross_entropy(m(batch, torch.as_tensor(train["a"][b])), torch.as_tensor(train["y"][b]))
            opt.zero_grad(); loss.backward(); opt.step()
    return m


if __name__ == "__main__":
    main()
