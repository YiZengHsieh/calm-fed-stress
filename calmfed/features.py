"""13 handcrafted features and 11 classical classifiers (Table III rows 1-11)."""
import numpy as np
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["HR", "SDNN", "RMSSD", "EDA_mean", "EDA_sd", "EDA_slope", "SCR_count", "EDA_maxderiv",
            "TEMP_mean", "TEMP_sd", "TEMP_slope", "RESP_rate", "RESP_amp"]


def _slope(x):
    t = np.arange(len(x))
    return np.polyfit(t, x, 1)[0] if np.std(x) > 0 else 0.0


def window_features(c, e, r, t, fc=64, fs=4):
    pk, _ = signal.find_peaks(c, distance=int(0.33 * fc), prominence=0.3)
    ibi = np.diff(pk) / fc
    ibi = ibi[(ibi > 0.3) & (ibi < 2.0)]
    hr = 60 / ibi.mean() if len(ibi) > 1 else np.nan
    sdnn = ibi.std() if len(ibi) > 2 else np.nan
    rmssd = np.sqrt(np.mean(np.diff(ibi) ** 2)) if len(ibi) > 2 else np.nan
    de = np.diff(e) * fs
    scr, _ = signal.find_peaks(e, prominence=0.1)
    f, p = signal.periodogram(r - r.mean(), fs, nfft=1024)
    band = (f >= 0.1) & (f <= 0.5)
    rr = 60 * f[band][np.argmax(p[band])] if band.any() and p[band].max() > 0 else np.nan
    return [hr, sdnn, rmssd, e.mean(), e.std(), _slope(e), len(scr), de.max() if len(de) else 0,
            t.mean(), t.std(), _slope(t), rr, r.std()]


def feature_matrix(d):
    F = np.array([window_features(*(d[m][i] for m in "cert")) for i in range(len(d["c"]))], float)
    return F


def classifiers(seed=0):
    sc = lambda m: make_pipeline(StandardScaler(), m)  # noqa: E731
    return {
        "HC + Logistic regression": sc(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "HC + LDA": sc(LinearDiscriminantAnalysis()),
        "HC + SVM (RBF)": sc(SVC(probability=True, class_weight="balanced", random_state=seed)),
        "HC + k-NN (k=9)": sc(KNeighborsClassifier(9)),
        "HC + Decision tree": DecisionTreeClassifier(max_depth=6, random_state=seed),
        "HC + Random forest": RandomForestClassifier(300, random_state=seed, n_jobs=2),
        "HC + Extra trees": ExtraTreesClassifier(300, random_state=seed, n_jobs=2),
        "HC + Gradient boosting": GradientBoostingClassifier(random_state=seed),
        "HC + AdaBoost": AdaBoostClassifier(random_state=seed),
        "HC + Gaussian NB": sc(GaussianNB()),
        "HC + MLP (64-32)": sc(MLPClassifier((64, 32), max_iter=500, random_state=seed)),
    }
