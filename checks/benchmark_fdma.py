import time
import numpy as np
from maswavespy.inversion import t_dc

alpha = np.array([1800., 2200., 2600.])
beta = np.array([185.5, 327.2, 563.7])
rho = np.array([1800., 1900., 2000.])
h = np.array([4., 10.])
lam = np.geomspace(3., 25., 44)
grid = np.arange(80.000000137, 650., 2.)
start = time.perf_counter()
for _ in range(20):
    pred = t_dc.compute_fdma(grid, 2., lam, 2, alpha, beta, rho, h, 600.)
elapsed = time.perf_counter() - start
brackets = []
for c, wavelength in zip(pred, lam):
    k = 2 * np.pi / wavelength
    args = (k, 2, alpha, beta, rho, h, alpha**2, beta**2)
    brackets.append(t_dc.fdma(c - 2., *args) * t_dc.fdma(c, *args) <= 0)
print("seconds_per_forward", elapsed / 20, "root_brackets", sum(brackets), "/", len(brackets))
print("range", pred.min(), pred.max(), "finite", np.isfinite(pred).all())
