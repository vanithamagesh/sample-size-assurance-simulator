import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from simulator import assurance, build_library, required_size, simulate

rng = np.random.default_rng(0)
FRACTIONS = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00])


def curve(N, b, gamma, gamma_late, floor):
    n = FRACTIONS * N
    e = b * n ** (-gamma)
    late = n > 0.10 * N
    e[late] = b * (0.10 * N) ** (-gamma) * (n[late] / (0.10 * N)) ** (-gamma_late)
    return n, np.maximum(e, floor)


completed = []
for _ in range(12):
    N = rng.integers(5_000, 100_000)
    g = rng.uniform(0.2, 0.5)
    n, e = curve(N, b=rng.uniform(2, 6), gamma=g, gamma_late=g * rng.uniform(0.4, 1.3), floor=0.01)
    completed.append({'n': n, 'err': e})
library = build_library(completed, n_pilot_sizes=(3, 4, 5, 6))

N = 40_000
n_all, e_true = curve(N, b=4.0, gamma=0.35, gamma_late=0.25, floor=0.01)
n_pilot = n_all[:5]
E = np.clip(e_true[:5, None] + rng.normal(0, 0.01, (5, 3)), 0.005, 0.99)

sizes = n_all[5:]
sim = simulate(n_pilot, E, sizes, library, m_plan=2_000, m_out=2_000, run_decay=0.25, rng=1)

pilot_acc = 1 - E[-1].mean()
target = pilot_acc + 0.03
print(f'pilot accuracy at {int(n_pilot[-1])} images: {pilot_acc:.3f}; target {target:.3f}')
for nstar in sizes:
    y = sim[nstar]['single']
    lo, med, hi = np.quantile(y, [0.05, 0.5, 0.95])
    print(f'{int(nstar):6d} images: median {med:.3f}, 90% interval {lo:.3f} to {hi:.3f}, assurance {assurance(y, target):.2f}')
size = required_size(sim, target, level=0.8)
print('smallest tested size with assurance 0.8:', int(size) if size else 'none of the tested sizes')
