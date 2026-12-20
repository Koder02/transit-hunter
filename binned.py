import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

lcs = lk.search_lightcurve("Kepler-10", mission="Kepler", author="Kepler").download_all()
lc = lcs.stitch().remove_nans().remove_outliers(sigma_upper=4, sigma_lower=20)
lc_flat = lc.flatten(window_length=901)

period = 0.8375168758437922          # the period BLS found
folded = lc_flat.fold(period=period, epoch_time=lc_flat.time[0])
binned = folded.bin(time_bin_size=0.005)
binned.scatter()
plt.xlim(-0.2, 0.2)
plt.savefig("4_folded_binned.png")
plt.close()
print("Done. Open 4_folded_binned.png")