"""
trainer.py
----------
Supervised training loop. Defaults follow the original code exactly:
Adam(lr=1e-3, weight_decay=1e-4), StepLR(step=10, gamma=0.1), 40 epochs,
batch 32, best checkpoint = lowest validation loss.
"""

import copy
import time
import numpy as np
import torch
import torch.nn as nn

from j1.eval.metrics import evaluate_scores

DEFAULT_TRAIN = dict(epochs=40, batch_size=32, lr=1e-3, weight_decay=1e-4,
                     step_size=10, gamma=0.1, select='val_loss')


def _batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, bs):
        yield idx[s:s + bs]


@torch.no_grad()
def predict(model, X, device, batch_size=256):
    model.eval()
    if len(X) == 0:
        return np.zeros((0, 64), dtype=np.float32)
    out = []
    for s in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(X[s:s + batch_size])).float().to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out, 0)


def train_supervised(model, X_tr, y_tr, X_va, y_va, device, cfg=None, seed=0, log=print):
    """Train with hard labels. Returns (best_model, history)."""
    cfg = {**DEFAULT_TRAIN, **(cfg or {})}
    rng = np.random.RandomState(seed)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=cfg['step_size'], gamma=cfg['gamma'])
    crit = nn.CrossEntropyLoss()
    best_val, best_state, hist = None, None, []
    for ep in range(cfg['epochs']):
        t0 = time.time()
        model.train()
        tl, tn = 0.0, 0
        for b in _batches(len(y_tr), cfg['batch_size'], True, rng):
            xb = torch.from_numpy(np.ascontiguousarray(X_tr[b])).float().to(device)
            yb = torch.from_numpy(y_tr[b]).long().to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
            tn += len(b)
        sched.step()
        s_va = predict(model, X_va, device)
        va_loss = float(nn.functional.cross_entropy(torch.from_numpy(s_va), torch.from_numpy(y_va).long()))
        va = evaluate_scores(s_va, y_va)
        crit_val = va_loss if cfg['select'] == 'val_loss' else -va['top1']
        if best_val is None or crit_val <= best_val:
            best_val, best_state = crit_val, copy.deepcopy(model.state_dict())
            best_ep = ep + 1
        hist.append(dict(epoch=ep + 1, train_loss=tl / tn, val_loss=va_loss, val_top1=va['top1'],
                         val_top5=va['top5'], sec=time.time() - t0))
        log(f"  ep {ep+1:02d} train {tl/tn:.4f} | val loss {va_loss:.4f} top1 {va['top1']:.2f} top5 {va['top5']:.2f}")
    model.load_state_dict(best_state)
    return model, dict(history=hist, best_epoch=best_ep, select=cfg['select'])
