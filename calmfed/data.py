"""Data preparation: Stress-Predict (labelled FL clients), WESAD S7 excerpt and NeuroKit2 recordings.

Every client's arrays are a dict with keys c (N, Tc), e, r, t (N, Ts), a (4,) availability,
y (N,) labels (or -1 when unlabelled).
"""
import os

import numpy as np
import pandas as pd
from scipy import signal

MOD = ("c", "e", "r", "t")
FC, FS = 64, 4


def _band(x, fs, lo, hi, order=2):
    nyq = fs / 2
    if lo and hi:
        b, a = signal.butter(order, [lo / nyq, hi / nyq], "band")
    elif hi:
        b, a = signal.butter(order, hi / nyq, "low")
    else:
        b, a = signal.butter(order, lo / nyq, "high")
    return signal.filtfilt(b, a, x)


def _resample(x, fs_in, fs_out):
    if fs_in == fs_out:
        return np.asarray(x, float)
    n = int(round(len(x) * fs_out / fs_in))
    return signal.resample_poly(x, fs_out * 100, int(fs_in * 100))[:n] if float(fs_in).is_integer() \
        else signal.resample(x, n)


def pdr_from_ppg(ppg, fs):
    """PPG-derived respiration: 0.1-0.5 Hz band of the PPG baseline, at 4 Hz."""
    base = _band(ppg, fs, 0.1, 0.5)
    return _resample(base, fs, FS)


def _zs(x, axis=-1):
    s = x.std(axis=axis, keepdims=True)
    return (x - x.mean(axis=axis, keepdims=True)) / np.where(s > 1e-8, s, 1)


def _empatica(path):
    raw = pd.read_csv(path, header=None).values
    t0, fs = float(raw[0, 0]), float(raw[1, 0])
    return t0, fs, raw[2:, 0].astype(float)


def windows(sig, t0_sig, fs, starts, win):
    n = int(round(win * fs))
    out = np.zeros((len(starts), n), np.float32)
    for i, s in enumerate(starts):
        k = int(round((s - t0_sig) * fs))
        seg = sig[max(k, 0):k + n]
        out[i, :len(seg)] = seg
    return out


def load_stress_predict(root, win=30.0, hop=10.0, purity=0.8, subjects=None):
    """Return {subject_id: client dict}. Labels come from the authors' per-second file."""
    lab = pd.read_csv(os.path.join(root, "Improved_All_Combined_hr_rsp_binary.csv"))
    clients = {}
    for sid in sorted(lab.Participant.unique()) if subjects is None else subjects:
        d = os.path.join(root, "Raw_data", f"S{sid:02d}")
        if not os.path.exists(os.path.join(d, "BVP.csv")):
            continue
        L = lab[lab.Participant == sid].sort_values("Time(sec)")
        tl, yl = L["Time(sec)"].values.astype(float), L["Label"].values.astype(int)
        tb, fb, bvp = _empatica(os.path.join(d, "BVP.csv"))
        te, fe, eda = _empatica(os.path.join(d, "EDA.csv"))
        tt, ft, tmp = _empatica(os.path.join(d, "TEMP.csv"))
        t_end = min(tb + len(bvp) / fb, te + len(eda) / fe, tt + len(tmp) / ft, tl[-1] + 1)
        t_beg = max(tb, te, tt, tl[0])
        starts = np.arange(t_beg, t_end - win + 1e-9, hop)
        sec = {int(t): y for t, y in zip(tl, yl)}
        keep, ys = [], []
        for s in starts:
            lbl = [sec.get(int(s) + j, -1) for j in range(int(win))]
            lbl = np.array([v for v in lbl if v >= 0])
            if len(lbl) < purity * win:
                continue
            frac = lbl.mean()
            if frac >= purity:
                keep.append(s); ys.append(1)
            elif frac <= 1 - purity:
                keep.append(s); ys.append(0)
        if not keep:
            continue
        keep = np.array(keep)
        bvp_c = _resample(bvp, fb, FC)
        pdr = pdr_from_ppg(bvp, fb)
        eda4, tmp4 = _resample(eda, fe, FS), _resample(tmp, ft, FS)
        c = _zs(windows(bvp_c, tb, FC, keep, win))
        e = windows(eda4, te, FS, keep, win)
        r = windows(pdr, tb, FS, keep, win)
        t = windows(tmp4, tt, FS, keep, win)
        # client-local normalisation (statistics never leave the device)
        e, r, t = [(x - x.mean()) / (x.std() + 1e-8) for x in (e, r, t)]
        clients[f"S{sid:02d}"] = {"c": c, "e": e.astype(np.float32), "r": r.astype(np.float32),
                                  "t": t.astype(np.float32), "a": np.ones(4, np.float32),
                                  "y": np.array(ys, np.int64), "t_start": keep}
    return clients


def _client_from_arrays(name, sigs, fs, win, hop, y=-1, t_from=0.0, t_to=None):
    """sigs: dict modality -> 1-D array at fs (None if absent)."""
    n = min(len(v) for v in sigs.values() if v is not None)
    t_to = n / fs if t_to is None else min(t_to, n / fs)
    starts = np.arange(t_from, t_to - win + 1e-9, hop)
    out = {"a": np.array([sigs.get(m) is not None for m in MOD], np.float32)}
    for m in MOD:
        x = sigs.get(m)
        if x is None:
            out[m] = np.zeros((len(starts), int(win * (FC if m == "c" else FS))), np.float32)
            continue
        target = FC if m == "c" else FS
        xr = _resample(x, fs, target)
        w = windows(xr, 0.0, target, starts, win)
        out[m] = _zs(w) if m == "c" else ((w - w.mean()) / (w.std() + 1e-8)).astype(np.float32)
    out["y"] = np.full(len(starts), y, np.int64)
    out["name"] = name
    return out


def load_wesad_s7(path, win=30.0, hop=10.0):
    """RespiBAN chest excerpt (700 Hz, 16-bit) -> physical units -> unlabelled client."""
    raw = np.loadtxt(path, comments="#", usecols=range(2, 10))
    ecg_raw, eda_raw, temp_raw, resp_raw = raw[:, 0], raw[:, 1], raw[:, 3], raw[:, 7]
    fs, nbits, vcc = 700, 16, 3.0
    ecg = ((ecg_raw / 2 ** nbits) - 0.5) * vcc / 1000 * 1000          # mV
    eda = ((eda_raw / 2 ** nbits) * vcc) / 0.12                       # uS
    vout = temp_raw * vcc / (2 ** nbits - 1)
    rntc = 1e4 * vout / (vcc - vout)
    temp = 1 / (1.12764514e-3 + 2.34282709e-4 * np.log(rntc) + 8.77303013e-8 * np.log(rntc) ** 3) - 273.15
    resp = ((resp_raw / 2 ** nbits) - 0.5) * 100                      # %
    ecg = _band(ecg, fs, 0.5, 30)
    return _client_from_arrays("WESAD-S7", {"c": ecg, "e": eda, "r": resp, "t": temp}, fs, win, hop)


def load_neurokit(win_ssl=30.0, hop=10.0):
    """NeuroKit2 bundled recordings as unlabelled SSL clients."""
    import neurokit2 as nk
    ev = nk.data("bio_eventrelated_100hz")
    r8 = nk.data("bio_resting_8min_100hz")
    r5 = nk.data("bio_resting_5min_100hz")
    return [
        _client_from_arrays("NK-event", {"c": ev["ECG"].values, "e": ev["EDA"].values,
                                         "r": ev["RSP"].values, "t": None}, 100, win_ssl, hop),
        _client_from_arrays("NK-rest8", {"c": r8["ECG"].values, "e": r8["EDA"].values,
                                         "r": r8["RSP"].values, "t": None}, 100, win_ssl, hop),
        _client_from_arrays("NK-rest5", {"c": r5["PPG"].values, "e": None,
                                         "r": r5["RSP"].values, "t": None}, 100, win_ssl, hop),
    ]


def neurokit_proxy(win=20.0, hop=2.0):
    """Proxy arousal task: stimulus session (1) vs resting session (0); confounded by recording."""
    import neurokit2 as nk
    ev = nk.data("bio_eventrelated_100hz")
    r8 = nk.data("bio_resting_8min_100hz")
    def mk(df, y, a, b):
        return _client_from_arrays("p", {"c": df["ECG"].values, "e": df["EDA"].values,
                                         "r": df["RSP"].values, "t": None}, 100, win, hop, y, a, b)
    tr = [mk(ev, 1, 0, 90), mk(r8, 0, 0, 300)]
    te = [mk(ev, 1, 100, 150), mk(r8, 0, 310, 506)]
    return tr, te


def concat(clients):
    keys = ("c", "e", "r", "t", "y")
    out = {k: np.concatenate([c[k] for c in clients]) for k in keys}
    out["a"] = np.concatenate([np.tile(c["a"], (len(c["y"]), 1)) for c in clients])
    return out


def dirichlet_label_skew(clients, alpha, seed=0):
    """Re-partition the pooled training windows across the same number of clients with
    Dirichlet(alpha) label proportions (smaller alpha = stronger skew)."""
    pool = concat(clients)
    rng = np.random.default_rng(seed)
    K = len(clients)
    idx_per_client = [[] for _ in range(K)]
    for cls in (0, 1):
        idx = rng.permutation(np.where(pool["y"] == cls)[0])
        p = rng.dirichlet(alpha * np.ones(K))
        cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            idx_per_client[k] += part.tolist()
    out = []
    for k, ix in enumerate(idx_per_client):
        ix = np.array(ix, int)
        if len(ix) < 8:
            continue
        out.append({m: pool[m][ix] for m in ("c", "e", "r", "t", "y")} | {"a": np.ones(4, np.float32)})
    return out
