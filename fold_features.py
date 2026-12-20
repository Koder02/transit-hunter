import numpy as np, time
from multiprocessing import Pool
from astropy.timeseries import BoxLeastSquares

SIGMA = 10
DT = 30 / 1440
NB = 200
PERIODS = np.exp(np.linspace(np.log(0.5), np.log(30), 6000))
DURS = np.array([0.05, 0.1, 0.2])
WORKERS = 3

def binned(phase, y, lo, hi):
    idx = np.floor((phase - lo) / (hi - lo) * NB).astype(int)
    ok = (idx >= 0) & (idx < NB)
    s = np.bincount(idx[ok], weights=y[ok], minlength=NB)
    c = np.bincount(idx[ok], minlength=NB)
    return np.where(c > 0, s / np.maximum(c, 1), 0.0)

def process(y):
    t = np.arange(len(y)) * DT
    r = BoxLeastSquares(t, y).power(PERIODS, DURS, objective="snr")
    i = np.argmax(r.power)
    P, t0, d = r.period[i], r.transit_time[i], r.duration[i]
    ph = ((t - t0 + P / 2) % P) - P / 2
    glob = binned(ph / P, y, -0.5, 0.5)
    loc = binned(ph, y, -4 * d, 4 * d)
    return np.stack([glob, loc]).astype(np.float32), P

if __name__ == "__main__":
    X = np.load(f"X_all_s{SIGMA}.npy").astype(np.float64)
    out, per = [], []
    start = time.time()
    with Pool(WORKERS) as pool:
        for k, (f, P) in enumerate(pool.imap(process, X, chunksize=1), 1):
            out.append(f); per.append(P)
            if k % 50 == 0:
                el = time.time() - start
                print(f"\r{k}/{len(X)}  elapsed {el/60:.1f} min  ~{el/k*(len(X)-k)/60:.1f} min left   ",
                      end="", flush=True)
    np.save("F_all.npy", np.array(out))
    np.save("P_all.npy", np.array(per))
    print("\nSaved F_all.npy", np.array(out).shape)