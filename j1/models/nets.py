"""
nets.py
-------
Beam-prediction networks.

TCOMRangeAngleCNN : exact copy of LeNet_RangeAngle from the original code
                    (github.com/umut-demirhan/Radar-aided-beam-prediction).
                    Requires a 256 x 64 input (3 x AvgPool(2,2) -> 2 x 32 x 8 = 512).
TCOMRangeAngleCNNAny: same layers, adaptive pooling to 32 x 8 before FC so that
                    resampled maps of other sizes can be used (identical for 256 x 64).
Paper1CNN         : the CNN used in Paper 1 (adaptive pooling, 1.09M parameters).
ResNet18Beam      : torchvision ResNet-18 with a 1-channel stem.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TCOMRangeAngleCNN(nn.Module):
    def __init__(self, num_beams=64):
        super().__init__()
        self.pool = nn.AvgPool2d((2, 2))
        self.conv1 = nn.Conv2d(1, 8, 3, padding='same')
        self.conv2 = nn.Conv2d(8, 16, 3, padding='same')
        self.conv3 = nn.Conv2d(16, 8, 3, padding='same')
        self.conv4 = nn.Conv2d(8, 4, 3, padding='same')
        self.conv5 = nn.Conv2d(4, 2, 3, padding='same')
        self.fc1 = nn.Linear(512, 4 * 64)
        self.fc2 = nn.Linear(4 * 64, 2 * 64)
        self.fc3 = nn.Linear(2 * 64, num_beams)

    def features(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.pool(self.conv3(x)))
        x = F.relu(self.pool(self.conv4(x)))
        x = F.relu(self.pool(self.conv5(x)))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x

    def forward(self, x):
        return self.fc3(self.features(x))


class TCOMRangeAngleCNNAny(TCOMRangeAngleCNN):
    def features(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.pool(self.conv3(x)))
        x = F.relu(self.pool(self.conv4(x)))
        x = F.relu(self.pool(self.conv5(x)))
        x = F.adaptive_avg_pool2d(x, (32, 8)) if x.shape[-2:] != (32, 8) else x
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x


class Paper1CNN(nn.Module):
    """Paper 1 architecture (Radar/model.py)."""
    def __init__(self, num_beams=64):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 8, (8, 8), padding='same'), nn.ReLU(),
            nn.Conv2d(8, 16, (3, 3), padding='same'), nn.ReLU(),
            nn.AvgPool2d((2, 1)),
            nn.Conv2d(16, 8, (3, 3), padding='same'), nn.ReLU(),
            nn.Conv2d(8, 4, (3, 3), padding='same'), nn.ReLU(),
            nn.AvgPool2d((2, 1)),
            nn.Conv2d(4, 2, (3, 3), padding='same'), nn.ReLU(),
            nn.AvgPool2d((2, 1)),
        )
        self.fc_block = nn.Sequential(
            nn.Linear(2 * 32 * 64, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.head = nn.Linear(128, num_beams)

    def features(self, x):
        x = self.conv_block(x)
        if x.shape[-2:] != (32, 64):
            # adaptive pooling on CPU: MPS does not support non-divisible sizes
            dev = x.device
            x = F.adaptive_avg_pool2d(x.cpu() if dev.type == 'mps' else x, (32, 64)).to(dev)
        return self.fc_block(torch.flatten(x, 1))

    def forward(self, x):
        return self.head(self.features(x))


class ResNet18Beam(nn.Module):
    def __init__(self, num_beams=64):
        super().__init__()
        from torchvision.models import resnet18
        net = resnet18(weights=None)
        net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Linear(512, num_beams)

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.features(x))


MODELS = {
    'tcom_cnn': TCOMRangeAngleCNN,
    'tcom_cnn_any': TCOMRangeAngleCNNAny,
    'paper1_cnn': Paper1CNN,
    'resnet18': ResNet18Beam,
}


def build_model(name, num_beams=64):
    return MODELS[name](num_beams)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class CueRadarCNN(nn.Module):
    """User-aware radar beam predictor.

    Inputs: radar map x (B,1,H,W), cue beam b_s (B,) from the last sweep,
    elapsed frames dt (B,) since that sweep. The TCOM conv trunk gives 512
    features; the cue is embedded and concatenated before the FC layers.
    use_radar=False gives the cue-only baseline (same head, no radar).
    """
    def __init__(self, num_beams=64, emb=16, max_dt=50, use_radar=True, any_size=True):
        super().__init__()
        self.trunk = (TCOMRangeAngleCNNAny if any_size else TCOMRangeAngleCNN)(num_beams)
        del self.trunk.fc1, self.trunk.fc2, self.trunk.fc3      # only the conv trunk is used
        if not use_radar:
            del self.trunk
        self.use_radar = use_radar
        self.max_dt = float(max_dt)
        self.cue = nn.Embedding(num_beams, emb)
        d_in = (512 if use_radar else 0) + emb + 1
        self.fc = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                nn.Linear(128, num_beams))

    def radar_features(self, x):
        t = self.trunk
        x = F.relu(t.conv1(x))
        x = F.relu(t.conv2(x))
        x = F.relu(t.pool(t.conv3(x)))
        x = F.relu(t.pool(t.conv4(x)))
        x = F.relu(t.pool(t.conv5(x)))
        if x.shape[-2:] != (32, 8):
            x = F.adaptive_avg_pool2d(x, (32, 8))
        return torch.flatten(x, 1)

    def forward(self, x, b_s, dt):
        parts = [self.cue(b_s), (dt.float() / self.max_dt).unsqueeze(1)]
        if self.use_radar:
            parts.insert(0, self.radar_features(x))  # noqa
        return self.fc(torch.cat(parts, 1))


MODELS['cue_radar_cnn'] = CueRadarCNN


class CueRadarSeqCNN(nn.Module):
    """Multi-frame user-aware radar predictor.

    x: (B, T, H, W) stack of the last T range-angle maps of the same pass
    (early fusion: frames are input channels). Optional cue (b_s, dt) as in
    CueRadarCNN; use_cue=False gives the multi-frame radar-only baseline.
    """
    def __init__(self, T=8, num_beams=64, emb=16, max_dt=50, use_cue=True):
        super().__init__()
        self.pool = nn.AvgPool2d((2, 2))
        self.conv1 = nn.Conv2d(T, 16, 3, padding='same')
        self.conv2 = nn.Conv2d(16, 16, 3, padding='same')
        self.conv3 = nn.Conv2d(16, 8, 3, padding='same')
        self.conv4 = nn.Conv2d(8, 4, 3, padding='same')
        self.conv5 = nn.Conv2d(4, 2, 3, padding='same')
        self.use_cue = use_cue
        self.max_dt = float(max_dt)
        self.cue = nn.Embedding(num_beams, emb) if use_cue else None
        d_in = 512 + (emb + 1 if use_cue else 0)
        self.fc = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                nn.Linear(128, num_beams))

    def radar_features(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.pool(self.conv3(x)))
        x = F.relu(self.pool(self.conv4(x)))
        x = F.relu(self.pool(self.conv5(x)))
        if x.shape[-2:] != (32, 8):
            x = F.adaptive_avg_pool2d(x, (32, 8))
        return torch.flatten(x, 1)

    def forward(self, x, b_s=None, dt=None):
        parts = [self.radar_features(x)]
        if self.use_cue:
            parts += [self.cue(b_s), (dt.float() / self.max_dt).unsqueeze(1)]
        return self.fc(torch.cat(parts, 1))
