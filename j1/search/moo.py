"""
moo.py
------
Multi-objective search over the sensing configuration (EXPERIMENT_DESIGN.md sec. 6B).

Objectives (minimized), per user load U:
    f1 = 100 - Top-1 (clear frames, validation passes)
    f2 = probing overhead O_U
    f3 = energy E_U [J / frame]
    f4 = latency L [ms]
Constraint: privacy (camera gene fixed to 0 when the camera is not allowed).

Accuracy does not depend on U (users are probed independently), so every configuration is
scored once on the data (memoized by its canonical name) and its costs are recomputed per U.
"""

import time
import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.core.callback import Callback

from j1.config_space import UPPER, SENSORS, decode, encode
from j1 import costs

OBJ_NAMES = ('err_top1_clear', 'overhead', 'energy_j', 'latency_ms')


class ScoreCache:
    """Memoized accuracy scores of configurations on one or more Evaluators (several validation
    sites are pooled frame-weighted: Top-1 over all their clear frames)."""

    def __init__(self, evaluators, sigma_db=0.0):
        self.Es = evaluators if isinstance(evaluators, (list, tuple)) else [evaluators]
        self.sigma, self.memo, self.n_unique, self.t = sigma_db, {}, 0, 0.0

    def score(self, cfg):
        k = cfg.name
        if k not in self.memo:
            t0 = time.time()
            rs = [E.evaluate(cfg, sigma_db=self.sigma, keep_per_pass=False) for E in self.Es]
            wc = np.array([r['n_clear'] for r in rs], float)
            wa = np.array([r['n_all'] for r in rs], float)
            wc = np.where(np.isnan([r['top1_clear'] for r in rs]), 0, wc)
            if wc.sum() == 0:                     # no clear frames (Sce35): fall back to all frames
                for r in rs:
                    r['top1_clear'] = r['top1_all']
                wc = wa
            self.memo[k] = dict(cfg=cfg,
                                top1_clear=float(np.dot(wc, np.nan_to_num([r['top1_clear'] for r in rs])) / wc.sum()),
                                top1_all=float(np.dot(wa, [r['top1_all'] for r in rs]) / wa.sum()),
                                loss_db=float(np.dot(wa, [r['loss_db'] for r in rs]) / wa.sum()),
                                flops=rs[0]['flops'], infer_ms=rs[0]['infer_ms'],
                                duty=float(np.dot(wa, [r.get('duty', 1.0) for r in rs]) / wa.sum()))
            self.n_unique += 1
            self.t += time.time() - t0
        return self.memo[k]


def objectives(rec, U, cost_scale=None):
    cfg = rec['cfg']
    return np.array([100.0 - rec['top1_clear'], costs.overhead(cfg, U),
                     costs.energy(cfg, U, rec['flops'], cost_scale, rec.get('duty', 1.0)), costs.latency(cfg, rec['infer_ms'], cost_scale)])


def norm_bounds(U):
    """Fixed normalization for HV/IGD (worst plausible value per objective)."""
    from j1.config_space import make
    worst = make(SENSORS, 16, 5, 'guided')
    e_max = costs.energy(worst, U, 5e6)
    return np.array([100.0, U * 1.25, e_max, 250.0])


class PopLog(Callback):
    """Keeps only each generation's population (X, F). Replaces save_history=True, which deep-copies the
    whole algorithm (and through the problem the evaluators, features and model) every generation."""

    def __init__(self):
        super().__init__()
        self.X, self.F = [], []

    def notify(self, algorithm):
        self.X.append(algorithm.pop.get('X').copy())
        self.F.append(algorithm.pop.get('F').copy())


class SensingProblem(ElementwiseProblem):
    def __init__(self, cache, available, U=1, allow_camera=True, cost_scale=None):
        xu = UPPER.copy()
        for i, m in enumerate(SENSORS):
            if not available.get(m, False) or (m == 'camera' and not allow_camera):
                xu[i] = 0
        super().__init__(n_var=len(UPPER), n_obj=4, xl=np.zeros(len(UPPER)), xu=xu, vtype=int)
        self.cache, self.available, self.U, self.cost_scale = cache, available, U, cost_scale

    def _evaluate(self, x, out, *args, **kwargs):
        cfg = decode(x, self.available)
        out['F'] = objectives(self.cache.score(cfg), self.U, self.cost_scale)


def make_algorithm(name, pop, seed):
    ops = dict(sampling=IntegerRandomSampling(),
               crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
               mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
               eliminate_duplicates=True)
    if name == 'nsga2':
        return NSGA2(pop_size=pop, **ops)
    if name == 'smsemoa':
        return SMSEMOA(pop_size=pop, **ops)
    ref = get_reference_directions('das-dennis', 4, n_partitions=5)          # 56 directions
    if name == 'nsga3':
        return NSGA3(ref_dirs=ref, pop_size=max(pop, len(ref)), **ops)
    if name == 'moead':
        o = {k: v for k, v in ops.items() if k != 'eliminate_duplicates'}
        return MOEAD(ref_dirs=ref, n_neighbors=10, prob_neighbor_mating=0.7, **o)
    raise ValueError(name)


def pareto(F):
    return NonDominatedSorting().do(np.asarray(F), only_non_dominated_front=True)


def run_moo(cache, available, U=1, allow_camera=True, algo='nsga2', pop=48, gens=60, seed=0, cost_scale=None):
    """Returns dict with the final non-dominated configurations and the HV trace."""
    prob = SensingProblem(cache, available, U, allow_camera, cost_scale)
    t0 = time.time()
    if algo == 'wsum':
        # B10: weighted-sum single-objective GA, one run per weight vector, same total budget
        nb = norm_bounds(U)
        W = get_reference_directions('energy', 4, n_points=12, seed=seed)
        g_each = max(2, (pop * gens) // (16 * len(W)))
        Xs, Fs_ = [], []
        for w in W:
            class WS(ElementwiseProblem):
                def __init__(s_):
                    super().__init__(n_var=prob.n_var, n_obj=1, xl=prob.xl, xu=prob.xu, vtype=int)

                def _evaluate(s_, x, out, *a, **k):
                    f = objectives(cache.score(decode(x, available)), U, cost_scale)
                    out['F'] = float(np.dot(w, f / nb))
            ga = GA(pop_size=16, sampling=IntegerRandomSampling(),
                    crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                    mutation=PM(eta=20, vtype=float, repair=RoundingRepair()), eliminate_duplicates=True)
            r = minimize(WS(), ga, ('n_gen', g_each), seed=seed, verbose=False)
            x = np.atleast_2d(r.X)[0]
            Xs.append(x)
            Fs_.append(objectives(cache.score(decode(x, available)), U, cost_scale))
        X, F = np.stack(Xs), np.stack(Fs_)
        hist = [F]
    elif algo == 'random':
        rng = np.random.RandomState(seed)
        X = np.stack([rng.randint(0, prob.xu + 1) for _ in range(pop * gens)])
        F = np.stack([objectives(cache.score(decode(x, available)), U, cost_scale) for x in X])
        hist = [F[:pop * (g + 1)] for g in range(gens)]
    else:
        log = PopLog()
        minimize(prob, make_algorithm(algo, pop, seed), ('n_gen', gens), seed=seed, callback=log, verbose=False)
        X = np.concatenate(log.X)
        F = np.concatenate(log.F)
        hist = [np.concatenate(log.F[:g + 1]) for g in range(len(log.F))]
    nb = norm_bounds(U)
    hv = HV(ref_point=np.full(4, 1.1))
    trace = [float(hv(h[pareto(h)] / nb)) for h in hist]
    visited = len({decode(x, available).name for x in X})     # distinct configurations this run evaluated
    nd = pareto(F)
    seen, front = set(), []
    for i in nd:
        cfg = decode(X[i], available)
        if cfg.name in seen:
            continue
        seen.add(cfg.name)
        front.append(dict(config=cfg.name, cfg=cfg.as_dict(), genome=encode(cfg).tolist(), F=F[i].tolist()))
    return dict(algo=algo, U=U, allow_camera=allow_camera, seed=seed, pop=pop, gens=gens, front=front,
                hv_trace=trace, hv=trace[-1], n_unique_evals=visited, n_evals=int(len(X)), wall_s=time.time() - t0)


def front_metrics(F_front, F_ref, U):
    nb = norm_bounds(U)
    return dict(hv=float(HV(ref_point=np.full(4, 1.1))(np.asarray(F_front) / nb)),
                igd=float(IGD(np.asarray(F_ref) / nb)(np.asarray(F_front) / nb)))


def knee_point(F, U):
    """Knee = front point closest (normalized) to the ideal point."""
    nb = norm_bounds(U)
    Fn = np.asarray(F) / nb
    ideal = Fn.min(0)
    return int(np.argmin(np.linalg.norm(Fn - ideal, axis=1)))


def min_cost_at_accuracy(records, U, delta=1.0, cost='energy_j', cost_scale=None):
    """Operator rule: cheapest configuration (by `cost`) with Top-1 >= best - delta."""
    Fs = np.stack([objectives(r, U, cost_scale) for r in records])
    best = Fs[:, 0].min()
    ok = np.where(Fs[:, 0] <= best + delta)[0]
    j = {'overhead': 1, 'energy_j': 2, 'latency_ms': 3}[cost]
    return int(ok[np.argmin(Fs[ok, j])])
