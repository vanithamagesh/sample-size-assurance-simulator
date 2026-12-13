import numpy as np

GAMMA_MIN = 0.01


def fit_power_law(n, mean_err):
    n = np.asarray(n, float)
    X = np.c_[np.ones(len(n)), -np.log(n)]
    H = np.linalg.pinv(X)
    return H, H @ np.log(np.asarray(mean_err, float))


def retention(n_pilot, err_pilot, n_target, err_target):
    eb = np.maximum(np.asarray(err_pilot, float), 1e-4)
    _, th = fit_power_law(n_pilot, eb)
    lek = np.log(eb[-1])
    lr = np.log(n_target / float(n_pilot[-1]))
    eo = max(float(err_target), 1e-4)
    return (lek - np.log(eo)) / (th[1] * lr), th[1]


def build_library(completed, n_pilot_sizes):
    kappas, prior = [], {}
    for k in n_pilot_sizes:
        gammas = []
        for c in completed:
            n, e = np.asarray(c['n'], float), np.asarray(c['err'], float)
            if len(n) <= k:
                continue
            kap_k = []
            for t in range(k, len(n)):
                kap, g = retention(n[:k], e[:k], n[t], e[t])
                if g >= GAMMA_MIN and np.isfinite(kap):
                    kap_k.append(kap)
            if kap_k:
                kappas.extend(kap_k)
                gammas.append(g)
        if gammas:
            g = np.asarray(gammas)
            prior[k] = (float(np.median(g)), float(((np.quantile(g, .75) - np.quantile(g, .25)) / 1.349) ** 2))
    kappas = np.asarray(kappas, float)
    if kappas.size == 0:
        raise ValueError('no usable completed curves: each needs a falling pilot curve and at least one larger size')
    return {'kappa': kappas / np.median(kappas), 'prior': prior}


def run_sd_at_limit(n, E, decay):
    E = np.asarray(E, float)
    v = [np.var(E[-1], ddof=1)]
    if len(E) > 1:
        v.append(np.var(E[-2], ddof=1) * (n[-1] / n[-2]) ** (-2 * decay))
    return float(np.sqrt(np.mean(v)))


def design_effect(correct, groups):
    correct = np.asarray(correct, float)
    u, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    aj = np.bincount(inv, correct) / cnt
    ab = correct.mean()
    k = len(u)
    vc = k / max(k - 1, 1) * np.sum((cnt / cnt.sum()) ** 2 * (aj - ab) ** 2)
    vb = max(ab * (1 - ab), 1e-6) / cnt.sum()
    return max(1.0, vc / vb)


def simulate(n, E, sizes, library, m_plan, m_out, run_decay, deff=1.0, B=2000, rng=None):
    rng = np.random.default_rng(rng)
    n = np.asarray(n, float)
    E = np.maximum(np.asarray(E, float), 0.5 / m_plan)
    k, R = E.shape
    if k not in library['prior']:
        raise KeyError(f'the library has no exponent prior for pilots with {k} sizes')
    H, _ = fit_power_law(n, E.mean(1))
    idx = rng.integers(0, R, (B, k, R))
    eb = np.take_along_axis(np.broadcast_to(E, (B, k, R)), idx, 2).mean(2)
    g = (np.log(eb) @ H.T)[:, 1]
    g0, tau2 = library['prior'][k]
    w = tau2 / (tau2 + g.var())
    g = g0 + w * (g - g0)
    lek = np.log(eb[:, -1])
    kap = rng.choice(library['kappa'], B)
    z_eval, z_run = rng.normal(size=B), rng.normal(size=B)
    nv = (1.0 / m_plan + 1.0 / m_out) * deff
    s_lim = run_sd_at_limit(n, E, run_decay)
    out = {}
    for nstar in sizes:
        lr = np.log(nstar / n[-1])
        a = np.clip(1 - np.exp(lek - g * lr * kap), 0, 1)
        sd_eval = np.sqrt(nv * np.maximum(a * (1 - a), 1e-6))
        sd_run = s_lim * (nstar / n[-1]) ** (-run_decay)
        out[nstar] = {'expected': a, 'single': np.clip(a + z_run * sd_run + z_eval * sd_eval, 0, 1)}
    return out


def assurance(draws, target):
    return float(np.mean(np.asarray(draws) >= target))


def required_size(sim, target, level):
    for nstar in sorted(sim):
        if assurance(sim[nstar]['single'], target) >= level:
            return nstar
    return None
