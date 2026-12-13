"""Download the public data used by CALM-Fed into data/ (not stored in this repository).

* Stress-Predict (Iqbal et al., MIT licence): per-second labels + Empatica E4 BVP/EDA/TEMP of S01-S35
  from https://github.com/italha-d/Stress-Predict-Dataset
* WESAD subject S7 RespiBAN excerpt (500,000 samples) from https://github.com/ubco-db/sampledata .
  WESAD is licensed for non-commercial academic use by its authors (Schmidt et al., ICMI 2018).
* NeuroKit2 example recordings are fetched by neurokit2 itself on first use.
"""
import argparse
import os
import time
import urllib.request

SP = "https://raw.githubusercontent.com/italha-d/Stress-Predict-Dataset/main/"
WESAD = "https://raw.githubusercontent.com/ubco-db/sampledata/main/data/S7_respiban_500K.txt"


def fetch(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dst + ".part", "wb") as f:
                f.write(r.read())
            os.replace(dst + ".part", dst)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--no-wesad", action="store_true")
    a = ap.parse_args()
    root = os.path.join(a.out, "stress-predict")
    fetch(SP + "Processed_data/Improved_All_Combined_hr_rsp_binary.csv",
          os.path.join(root, "Improved_All_Combined_hr_rsp_binary.csv"))
    for i in range(1, 36):
        s = f"S{i:02d}"
        for f in ("BVP.csv", "EDA.csv", "TEMP.csv", f"tags_{s}.csv"):
            fetch(f"{SP}Raw_data/{s}/{f}", os.path.join(root, "Raw_data", s, f))
        print(s, flush=True)
    if not a.no_wesad:
        fetch(WESAD, os.path.join(a.out, "wesad", "S7_respiban_500K.txt"))
    try:
        import neurokit2 as nk
        for name in ("bio_eventrelated_100hz", "bio_resting_8min_100hz", "bio_resting_5min_100hz"):
            nk.data(name)
    except Exception as e:
        print("NeuroKit2 example data not fetched:", e)
    print("done")
