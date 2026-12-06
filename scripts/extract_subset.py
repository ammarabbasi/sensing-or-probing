"""
extract_subset.py
-----------------
PILOT: extract camera features and LiDAR maps for a subset of vehicle passes,
streamed from the scenario zips (no full extraction).

Camera : ImageNet-pretrained ResNet-18 (torchvision) on the 224x224-resized image:
         cam_feat (512, global average) and cam_strip (512 x 7 horizontal strips,
         averaged over height, left to right).
LiDAR  : bird's-eye range-azimuth occupancy map around the BS: azimuth 2-degree
         bins over 360 deg (180), range 0.5 m bins over 0-60 m (120); each cell
         holds the max point height (above the lowest point) -> (120, 180) float16.

Output: processed_multi/scenarioXX/subset/
    rows.npy (indices into the site arrays), cam_feat.npy (n, 512) float16,
    lidar_map.npy (n, 120, 180) float16, passes.npy

Usage: python scripts/extract_subset.py --sites 31 34 --passes 20
       python scripts/extract_subset.py --sites 31 32 33 34 --passes 0 --out full
"""

import os
import io
import sys
import csv
import zipfile
import argparse
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import PROCESSED_DIR, SCENARIO_DIR, SCENARIOS  # noqa: E402
from j1.utils import get_device  # noqa: E402

R_MAX, R_BIN, A_BIN = 60.0, 0.5, 2.0
NR, NA = int(R_MAX / R_BIN), int(360 / A_BIN)


def lidar_map(ply_bytes):
    head, _, body = ply_bytes.partition(b'end_header')
    pts = np.array(body.split(), dtype=np.float32)
    ncol = 4 if b'intensity' in head else 3
    pts = pts[: (len(pts) // ncol) * ncol].reshape(-1, ncol)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.hypot(x, y)
    az = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
    keep = (r > 1.0) & (r < R_MAX)
    ri = (r[keep] / R_BIN).astype(int)
    ai = (az[keep] / A_BIN).astype(int) % NA
    h = z[keep] - (np.percentile(z, 2) if len(z) else 0.0)
    M = np.zeros((NR, NA), np.float32)
    np.maximum.at(M, (ri, ai), np.clip(h, 0, 5))
    return M.astype(np.float16)


def build_cam_model(device):
    from torchvision.models import resnet18, ResNet18_Weights
    w = ResNet18_Weights.IMAGENET1K_V1
    m = resnet18(weights=w)
    trunk = torch.nn.Sequential(*list(m.children())[:-2])     # -> (B, 512, 7, 7)
    return trunk.eval().to(device), w.transforms()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', type=int, nargs='+', default=[31, 34])
    ap.add_argument('--passes', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='subset', help="output folder name ('full' with --passes 0 = all passes)")
    ap.add_argument('--no_lidar', action='store_true', help='camera only (e.g. Sce9: 2-D LiDAR scans, not used)')
    args = ap.parse_args()
    device = get_device()
    cam, tf = build_cam_model(device)
    for sid in args.sites:
        cfg = SCENARIOS[sid]
        d = os.path.join(PROCESSED_DIR, f'scenario{sid}')
        seq = np.load(os.path.join(d, 'seq_index.npy'))
        ci = np.load(os.path.join(d, 'csv_index.npy'))
        passes = np.random.RandomState(args.seed).permutation(np.unique(seq))
        if args.passes > 0:
            passes = passes[:args.passes]
        rows = np.where(np.isin(seq, passes))[0]
        if cfg['zip']:
            zf = zipfile.ZipFile(os.path.join(SCENARIO_DIR, cfg['zip']))
            recs = list(csv.DictReader(io.TextIOWrapper(zf.open(cfg['prefix'] + cfg['csv']), encoding='utf-8-sig')))
            read = lambda rel: zf.read(cfg['prefix'] + rel.lstrip('./'))           # noqa: E731
        else:                                    # extracted folder (Sce9)
            zf = None
            root = os.path.join(SCENARIO_DIR, cfg['name'])
            recs = list(csv.DictReader(open(os.path.join(root, cfg['csv']), encoding='utf-8-sig')))
            read = lambda rel: open(os.path.join(root, rel.lstrip('./')), 'rb').read()  # noqa: E731
        use_lidar = cfg['lidar'] and not args.no_lidar
        feats, maps, strips = [], [], []
        batch = []
        for k, j in enumerate(rows):
            rec = recs[ci[j]]
            img = Image.open(io.BytesIO(read(rec['unit1_rgb']))).convert('RGB')
            batch.append(tf(img))
            if use_lidar:
                maps.append(lidar_map(read(rec['unit1_lidar'])))
            if len(batch) == 64 or k == len(rows) - 1:
                with torch.no_grad():
                    fm = cam(torch.stack(batch).to(device)).float()            # (B, 512, 7, 7)
                    feats.append(fm.mean((2, 3)).cpu().numpy().astype(np.float16))
                    strips.append(fm.mean(2).cpu().numpy().astype(np.float16))  # (B, 512, 7) left->right
                batch = []
            if (k + 1) % 500 == 0:
                print(f'  scenario{sid}: {k+1}/{len(rows)}', flush=True)
        if zf:
            zf.close()
        out = os.path.join(d, args.out)
        os.makedirs(out, exist_ok=True)
        np.save(os.path.join(out, 'rows.npy'), rows)
        np.save(os.path.join(out, 'passes.npy'), passes)
        np.save(os.path.join(out, 'cam_feat.npy'), np.concatenate(feats))
        np.save(os.path.join(out, 'cam_strip.npy'), np.concatenate(strips))
        if maps:
            np.save(os.path.join(out, 'lidar_map.npy'), np.stack(maps))
        print(f'scenario{sid}: {len(rows)} frames from {len(passes)} passes -> {out}', flush=True)


if __name__ == '__main__':
    main()
