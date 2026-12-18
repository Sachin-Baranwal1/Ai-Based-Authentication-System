"""
Compute the metrics the reviewers asked for from YOUR real trial log.

CSV columns (one row per authentication attempt):
  subject   - volunteer id (used to keep calibration and test subjects disjoint)
  split     - "calib" or "test"
  kind      - genuine | impostor | print | replay
              (impostor = a different real person trying the claimed identity)
  distance  - Euclidean distance to the claimed user's template
  blink_ok  - 1 if a natural blink was detected in the window, else 0
  texture_ok- 1 if the texture check did NOT flag a replay artefact, else 0

Usage:  python evaluate.py trials.csv
Threshold tau is chosen on the calib split (at EER) and applied to the test split.
"""
import sys
import numpy as np, pandas as pd

def far_frr(gen, imp, tau):
    return (imp < tau).mean() * 100, (gen >= tau).mean() * 100

def pick_tau(gen, imp):
    cands = np.unique(np.concatenate([gen, imp]))
    best = min(cands, key=lambda t: abs(far_frr(gen, imp, t)[0] - far_frr(gen, imp, t)[1]))
    return float(best)

def accepted(df, cfg, tau):
    match = df.distance < tau
    if cfg == "A: face only":
        return match
    if cfg == "B: A + blink":
        return match & (df.blink_ok == 1)
    return match & (df.blink_ok == 1) & (df.texture_ok == 1)

df = pd.read_csv(sys.argv[1])
cal, test = df[df.split == "calib"], df[df.split == "test"]
assert not set(cal.subject) & set(test.subject), "calib and test subjects overlap!"

tau = pick_tau(cal[cal.kind == "genuine"].distance.values,
               cal[cal.kind == "impostor"].distance.values)
print(f"tau (chosen on calib at EER) = {tau:.4f}")

g = test[test.kind == "genuine"].distance.values
i = test[test.kind == "impostor"].distance.values
far, frr = far_frr(g, i, tau)
print(f"Matching stage, test set: FAR={far:.2f}%  FRR={frr:.2f}%  (n_gen={len(g)}, n_imp={len(i)})\n")

rows = []
for cfg in ["A: face only", "B: A + blink", "C: B + texture"]:
    acc = accepted(test, cfg, tau)
    gen = test.kind == "genuine"
    bpcer = 100 - acc[gen].mean() * 100
    r = {"config": cfg}
    apcers = []
    for k in ["print", "replay"]:
        m = test.kind == k
        if m.any():
            a = acc[m].mean() * 100
            r[f"APCER-{k}"] = f"{a:.1f} ({acc[m].sum()}/{m.sum()})"
            apcers.append(a)
    r["BPCER"] = f"{bpcer:.1f} ({(~acc[gen]).sum()}/{gen.sum()})"
    r["ACER"] = f"{(max(apcers) + bpcer) / 2:.1f}"   # ISO 30107-3: worst-case APCER
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
print("\nRates are shown as % (k/n). Copy these into Table III and report k/n so readers can judge sample size.")
