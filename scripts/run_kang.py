"""
run_kang.py
-----------
Baselines B12 (feedback-only innovation tracker) and B13 (probe-verified sensing controller) of
Kang et al., arXiv 2610.20196, reimplemented in j1/kang.py, on the TEST passes of one trained run.
B12 slack delta is selected on the validation passes; B13 uses the paper's fixed delta = 0.6 and
is run with several sensing proposals (camera = the paper's vision arm, GPS, and all sensors).

Output: results/baselines/<run>_kang.json      Usage: python scripts/run_kang.py --run within_s31_f0_seed0
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR  # noqa: E402
from j1.runs import load_run  # noqa: E402
from j1.select import Evaluator, bootstrap_ci  # noqa: E402
from j1.config_space import SENSORS  # noqa: E402
from j1.kang import KangRunner, select_delta, PAPER, DELTA_CURVE  # noqa: E402
from j1.utils import get_device, save_json, timestamp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    device = get_device(args.device)
    R = load_run(args.run, device)
    sp, feats = R['splits'], R['feats']
    (tsid, tidx), = sp['test'].items()
    available = {m: all(feats[s].available[m] for s in list(sp['val']) + [tsid]) for m in SENSORS}
    E_val = [Evaluator(R['model'], R['gnorm'], feats[s], idx, device) for s, idx in sp['val'].items()]
    E = Evaluator(R['model'], R['gnorm'], feats[tsid], tidx, device)
    delta = select_delta([KangRunner(e, ()) for e in E_val])
    recs = []
    K = KangRunner(E, ())
    r = K.metrics(*K.run(delta, sensing=False))
    r.update(baseline='B12', config=f'innovation_tracker|delta{delta}', delta=delta)
    r['top1_clear_ci'] = bootstrap_ci(r['per_pass'], 0, 1)
    recs.append(r)
    for dl in DELTA_CURVE:                       # the whole feedback-only curve (probes vs loss)
        r = K.metrics(*K.run(dl, sensing=False))
        r.update(baseline='B12_curve', config=f'innovation_tracker|delta{dl}', delta=dl)
        recs.append(r)
    arms = [('camera',), ('gps',), tuple(m for m in SENSORS if available[m])]
    for sens in arms:
        if not all(available[m] for m in sens):
            continue
        K = KangRunner(E, sens)
        r = K.metrics(*K.run(PAPER['delta_ctrl'], sensing=True))
        r.update(baseline='B13', config='probe_verified|' + '+'.join(sens), delta=PAPER['delta_ctrl'])
        r['top1_clear_ci'] = bootstrap_ci(r['per_pass'], 0, 1)
        recs.append(r)
    for r in recs:
        print(f"{r['baseline']:4s} {r['config']:36s} top1_clear {r['top1_clear']:5.1f}  loss {r['loss_db']:.3f} dB  "
              f"probes/frame {r['probes_per_frame']:.2f} (with setup {r['probes_per_frame_with_setup']:.2f})  "
              f"model runs {100 * r['model_run_frac']:.1f}%", flush=True)
    path = os.path.join(RESULTS_DIR, 'baselines', f'{args.run}_kang.json')
    save_json(dict(run=args.run, created=timestamp(), available=available, paper_constants=PAPER, records=recs), path)
    print(f'saved {path}', flush=True)


if __name__ == '__main__':
    main()
