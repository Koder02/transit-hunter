import numpy as np
import lightkurve as lk
import matplotlib
matplotlib.use("Agg")          # save plots to files instead of popping up windows
import matplotlib.pyplot as plt

print("1/5 Downloading (cached after first time)...")
lcs = lk.search_lightcurve("Kepler-10", mission="Kepler", author="Kepler").download_all()
lc = lcs.stitch()
print("   points:", len(lc))

print("2/5 Cleaning...")
lc = lc.remove_nans().remove_outliers(sigma_upper=4, sigma_lower=20)
lc_flat = lc.flatten(window_length=901)
lc_flat.plot()
plt.title("Flattened light curve")
plt.savefig("2_flat.png")
plt.close()

print("3/5 Running BLS (should take under a minute)...")
periods = np.linspace(0.5, 5, 20000)
pg = lc_flat.to_periodogram(method="bls", period=periods, duration=[0.04, 0.08, 0.12])
pg.plot()
plt.savefig("3_periodogram.png")
plt.close()

print("4/5 Results")
print("Best period (days):", pg.period_at_max_power)
print("Transit depth:", pg.depth_at_max_power)

print("5/5 Folding...")
folded = lc_flat.fold(period=pg.period_at_max_power, epoch_time=pg.transit_time_at_max_power)
binned = folded.bin(time_bin_size=0.005)   # average into ~7-minute bins
binned.scatter()
plt.xlim(-0.2, 0.2)
plt.ylim(0.9997, 1.0002)
plt.savefig("4_folded_binned.png")
plt.close()