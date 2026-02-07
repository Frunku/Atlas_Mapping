"""
Created on Sat Jan  10 14:21:54 2026

@author: frank
"""

import os
import random

import numpy as np


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image
import matplotlib.pyplot as plt
import umap


# CONFIG / settings

DATA_ROOT = "CUB_200_2011"        # path to CUB dataset folder
BATCH_SIZE = 16
MAX_ACTIVATION_SAMPLES = 300     # how many activation vectors to collect
GRID_SIZE = 2                    # grid (GRID_SIZE x GRID_SIZE)
TOPK_PER_BIN = 20                # number used to compute bin direction
UMAP_NEIGHBORS = 5
PCA_DIM = 150                    # dims to keep for PCA whitening (k)
IMAGE_SIZE = 448                 # generated image size (square)
INVERT_STEPS = 600               # optimization steps per restart
RESTARTS = 1
LR = 0.05
TV_WEIGHT = 5e-3
L2_WEIGHT = 1e-6
SOFTMAX_BETA = 10.0
SEED = 42

# choose layer: one of "layer1", "layer2", "layer3", "layer4"
LAYER = "layer3"

# device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# imagenet normalization for input images
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# number of classes in CUB
NUM_CLASSES = 200

# random seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Dataset wrapper for CUB-200

class CUB200Dataset(Dataset):
    def __init__(self, root, split_train=True, image_size=IMAGE_SIZE):
        self.root = root
        def read_map(fname):
            m = {}
            with open(os.path.join(root, fname), "r") as f:
                for l in f:
                    parts = l.strip().split(maxsplit=1)
                    if len(parts) == 2:
                        i, v = parts
                        m[int(i)] = v
            return m

        images = read_map("images.txt")  # index -> relative path
        labels = read_map("image_class_labels.txt")  # index -> class (1-indexed)
        split  = read_map("train_test_split.txt")   # index -> "1" if train else "0"

        # choose the ids for training (split == "1")
        ids = [i for i in images if split.get(i, "0") == ("1" if split_train else "0")]
        ids.sort()
        self.ids = ids
        self.images = images
        # convert class labels to 0-indexed ints
        self.labels = {i: int(labels[i]) - 1 for i in ids}

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        i = self.ids[idx]
        path = os.path.join(self.root, "images", self.images[i])
        img = Image.open(path).convert("RGB")
        return self.transform(img), self.labels[i]


# model wrapper that returns intermediate features

class ResNetFeatures(nn.Module):
    def __init__(self, layer="layer3", pretrained=True):
        super().__init__()
        # load resnet18
        try:
            # newer torchvision versions:
            net = resnet18(weights="IMAGENET1K_V1") if pretrained else resnet18(weights=None)
        except Exception:
            # fall back to older API
            net = resnet18(pretrained=pretrained)
        # extract pieces
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        assert layer in ("layer1","layer2","layer3","layer4")
        self.layer = layer

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        if self.layer == "layer1":
            return x
        x = self.layer2(x)
        if self.layer == "layer2":
            return x
        x = self.layer3(x)
        if self.layer == "layer3":
            return x
        return self.layer4(x)


# Collect activations 

def collect_activations(model, loader, max_samples=MAX_ACTIVATION_SAMPLES, device=DEVICE):
    model = model.to(device).eval()
    acts = []
    labels = []

    with torch.no_grad():
        for imgs, cls in loader:
            imgs = imgs.to(device)
            feats = model(imgs)  # shape (B, C, H, W)
            B, C, H, W = feats.shape
            # prepare as numpy-friendly
            feats_np = feats.cpu().numpy()
            cls_np = cls.cpu().numpy()
            for b in range(B):
                if H > 2 and W > 2:
                    y = random.randint(1, H-2)
                    x = random.randint(1, W-2)
                    idx = y * W + x
                else:
                    idx = random.randint(0, H*W - 1)
                vec = feats_np[b, :, idx // W, idx % W]  # C-dim
                acts.append(vec.copy())
                labels.append(int(cls_np[b]))
                if len(acts) >= max_samples:
                    return np.array(acts), np.array(labels)
    return np.array(acts), np.array(labels)


# PCA whitening (numpy)
# returns Xw (N x k) and transform dict with mean,Vt,S

def whiten_pca(X, k=PCA_DIM):
    n, d = X.shape
    k = min(k, n, d)
    mean = X.mean(axis=0)
    Xc = X - mean
    # economy SVD
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Vt = Vt[:k, :]         # (k, d)
    S = S[:k]              # (k,)
    Xw = (Xc @ Vt.T) / np.sqrt(S + 1e-8)  # (n, k)
    tr = {"mean": mean.astype(np.float32), "Vt": Vt.astype(np.float32), "S": S.astype(np.float32)}
    return Xw.astype(np.float32), tr


# Build UMAP bins and per-bin histograms

def build_bins(Xw, labels, grid_size=GRID_SIZE, umap_neighbors=UMAP_NEIGHBORS):
    reducer = umap.UMAP(
        n_neighbors=umap_neighbors,
        min_dist=0.0,
        metric="cosine",
        random_state=SEED
    )
    coords = reducer.fit_transform(Xw)  # (N,2)
    # normalize coords to [0,1]
    coords = (coords - coords.min(axis=0)) / (coords.ptp(axis=0) + 1e-8)
    bins = [[] for _ in range(grid_size*grid_size)]
    for i, (x, y) in enumerate(coords):
        gx = min(grid_size - 1, int(x * grid_size))
        gy = min(grid_size - 1, int(y * grid_size))
        bins[gy*grid_size + gx].append(i)

    # per-bin class histograms (prob distribution)
    bin_hists = []
    for idxs in bins:
        if len(idxs) == 0:
            bin_hists.append(None)
        else:
            h = np.bincount(labels[idxs], minlength=NUM_CLASSES).astype(np.float32)
            h = h / (h.sum() + 1e-8)
            bin_hists.append(h)
    return bins, bin_hists


# Compute bin directions in PCA-whitened space
# For each bin, select top-n activation vectors by norm and average them

def compute_bin_dirs(Xw, bins, topk=TOPK_PER_BIN):
    dirs = []
    for idxs in bins:
        if not idxs:
            dirs.append(None)
            continue
        v = Xw[np.array(idxs)]
        norms = np.linalg.norm(v, axis=1)
        k = min(topk, v.shape[0])
        top_idx = np.argsort(norms)[-k:]
        d = v[top_idx].mean(axis=0)
        nrm = np.linalg.norm(d) + 1e-8
        dirs.append(d / nrm)
    return dirs


# Select strongest K bins by projection magnitude

def select_strongest_bins(Xw, dirs, k):
    scores = []
    for i, d in enumerate(dirs):
        if d is None:
            continue
        # projection of Xw rows onto d, take max (how strongly this direction appears in dataset)
        proj = Xw @ d
        score = float(np.max(proj))
        scores.append((score, i))
    scores.sort(reverse=True, key=lambda x: x[0])
    selected = [i for _, i in scores[:k]]
    return selected


# Fourier image parameterization (complex frequencies)

class FourierImage(nn.Module):
    def __init__(self, size, device=DEVICE):
        super().__init__()
        self.size = size
        ny = size
        nx = size // 2 + 1  # for rfft
        # real+imag channels: last dim 2 -> view_as_complex
        # shape: (1, 3, ny, nx, 2)
        freqs = torch.randn(1, 3, ny, nx, 2) * 0.01
        self.freqs = nn.Parameter(freqs)  # learnable
        # radially-decaying multiplier to bias low frequencies
        fy = torch.linspace(-0.5, 0.5, ny)
        fx = torch.linspace(0.0, 0.5, nx)
        rad = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
        decay = 1.0 / (1.0 + rad * size)  # shape (ny, nx)
        # make buffer shapes broadcastable: (1,1,ny,nx)
        self.register_buffer("decay", decay.view(1, 1, ny, nx).to(device))

    def forward(self):
        # convert last dim (real,imag) into complex dtype
        complex_freqs = torch.view_as_complex(self.freqs)  # shape (1,3,ny,nx), dtype complex64
        # apply decay (real) -> broadcasting multiplies complex by real
        complex_freqs = complex_freqs * self.decay
        # inverse rfft2 -> (1,3,H,W)
        img = torch.fft.irfft2(complex_freqs, s=(self.size, self.size), norm="ortho")
        # normalize per-image
        img = img - img.mean(dim=(2,3), keepdim=True)
        img = img / (img.std(dim=(2,3), keepdim=True) + 1e-8)
        # clamp and scale to [0,1]
        img = img.clamp(-2.5, 2.5)
        img = (img + 2.5) / 5.0
        return img  # in [0,1]


# Regularizers: total variation and L2 on pixel space

def total_variation(x):
    # x shape (B, C, H, W)
    dh = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
    dw = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
    return dh + dw


# Invert a PCA-whitened direction to an image

def invert_direction(model, d_np, tr, device=DEVICE,
                     image_size=IMAGE_SIZE, steps=INVERT_STEPS, lr=LR,
                     tv_weight=TV_WEIGHT, l2_weight=L2_WEIGHT, restarts=RESTARTS):
    """
    d_np: numpy array (k,) direction in PCA-whitened space
    tr: dict with 'mean' (d,), 'Vt' (k,d_orig), 'S' (k,)
    Returns best image tensor (C,H,W) in [0,1]
    """
    model = model.to(device).eval()

    mean = torch.tensor(tr["mean"], dtype=torch.float32, device=device)  # (C,)
    Vt = torch.tensor(tr["Vt"], dtype=torch.float32, device=device)      # (k, C)
    invs = torch.tensor(1.0 / np.sqrt(tr["S"] + 1e-8), dtype=torch.float32, device=device)  # (k,)

    d = torch.tensor(d_np, dtype=torch.float32, device=device)  # (k,)

    best_img = None
    best_score = -1e9

    for r in range(restarts):
        imgp = FourierImage(image_size, device=device).to(device)
        optimizer = torch.optim.Adam(imgp.parameters(), lr=lr)

        for step in range(steps):
            optimizer.zero_grad()
            img = imgp()  # shape (1,3,H,W) in [0,1]

            # normalize to Imagenet stats + add batch dimension
            img_norm = (img - torch.tensor(IMAGENET_MEAN, device=device).view(1,3,1,1)) / torch.tensor(IMAGENET_STD, device=device).view(1,3,1,1)

            feats = model(img_norm)  # (1, C, Hf, Wf)
            B, C, Hf, Wf = feats.shape
            P = Hf * Wf
            feats_flat = feats.permute(0,2,3,1).reshape(P, C)  # (P, C)

            # project to PCA-whitened coordinates:
            f_centered = feats_flat - mean.view(1, -1)   # broadcasting
            # (P, C) @ (C, k) -> (P, k) but Vt is (k, C) so Vt.T is (C, k)
            f_pca = (f_centered @ Vt.T) * invs.view(1, -1)  # (P, k)
            # responses to d
            responses = (f_pca @ d).view(Hf, Wf)  # (Hf, Wf)

            # center bias to encourage central activations
            yy = torch.linspace(-1, 1, Hf, device=device)
            xx = torch.linspace(-1, 1, Wf, device=device)
            yyg, xxg = torch.meshgrid(yy, xx, indexing="ij")
            center_bias = torch.exp(-(xxg**2 + yyg**2) * 2.0).to(device)

            # main objective maximize weighted mean response
            obj = (responses * center_bias).mean()
            loss = -obj

            # TV and L2 regularization on pixel range [0,1] image
            loss = loss + tv_weight * total_variation(img) + l2_weight * (img**2).mean()

            loss.backward()
            optimizer.step()

            # optional: small clamping of frequency parameters to stabilize
            with torch.no_grad():
                # keep frequencies in a reasonable range
                imgp.freqs[:] = torch.clamp(imgp.freqs, -1.0, 1.0)

        # evaluate score using max response after final optimization
        with torch.no_grad():
            img = imgp().detach()
            img_norm = (img - torch.tensor(IMAGENET_MEAN, device=device).view(1,3,1,1)) / torch.tensor(IMAGENET_STD, device=device).view(1,3,1,1)
            feats = model(img_norm)
            P = feats.shape[2]*feats.shape[3]
            feats_flat = feats.permute(0,2,3,1).reshape(P, feats.shape[1])
            f_centered = feats_flat - mean.view(1, -1)
            f_pca = (f_centered @ Vt.T) * invs.view(1, -1)
            responses = f_pca @ d
            score = float(responses.max().cpu().numpy())

            if score > best_score:
                best_score = score
                best_img = img[0].cpu().clamp(0.0, 1.0)  # (3,H,W) in [0,1]

    return best_img, best_score


# Load class names

def load_class_names(root):
    names = {}
    with open(os.path.join(root, "classes.txt"), "r") as f:
        for l in f:
            parts = l.strip().split(maxsplit=1)
            if len(parts) == 2:
                i, n = parts
                names[int(i)-1] = n.replace("_", " ")
    return names


# Visualization utility

def visualize_grid(imgs, grid_size=GRID_SIZE, figsize=(10,10), titles=None):
    fig, ax = plt.subplots(grid_size, grid_size, figsize=figsize)
    for i, a in enumerate(ax.flat):
        a.axis("off")
        if i < len(imgs) and imgs[i] is not None:
            img = imgs[i].permute(1,2,0).numpy()  # HWC
            img = np.clip(img, 0, 1)
            a.imshow(img)
            if titles is not None:
                a.set_title(titles[i], fontsize=8)
    plt.tight_layout()
    plt.show()

#=======================================================================================
# Main 
def main():
    print("Device:", DEVICE)
    # dataset and loader
    dataset = CUB200Dataset(DATA_ROOT)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    # model
    model = ResNetFeatures(layer=LAYER, pretrained=True)
    model.to(DEVICE).eval()
    print(f"Using model ResNet18, features from {LAYER}")

    # collect activations
    print("Collecting activations...")
    acts, labels = collect_activations(model, loader, max_samples=MAX_ACTIVATION_SAMPLES, device=DEVICE)
    print("Collected", acts.shape[0], "activation vectors of dim", acts.shape[1])

    # PCA whitening
    print("Whitening via PCA (k=%d) ..." % PCA_DIM)
    acts_w, tr = whiten_pca(acts, k=PCA_DIM)
    print("Whitened shape:", acts_w.shape)

    # build bins with UMAP
    print("Embedding with UMAP and building bins...")
    bins, hists = build_bins(acts_w, labels, grid_size=GRID_SIZE, umap_neighbors=UMAP_NEIGHBORS)
    for i, b in enumerate(bins):
        print(f"Bin {i}: {len(b)} items")

    # compute bin directions
    print("Computing bin directions...")
    dirs = compute_bin_dirs(acts_w, bins, topk=TOPK_PER_BIN)

    # select strongest bins
    K = GRID_SIZE * GRID_SIZE
    strongest = select_strongest_bins(acts_w, dirs, K)
    print("Selected strongest bins:", strongest)

    # invert each selected direction to an image
    print("Inverting directions to images (this may take several minutes depending on INVERT_STEPS/RESTARTS)...")
    images = []
    scores = []
    for idx in strongest:
        if dirs[idx] is None:
            images.append(None)
            scores.append(None)
            continue
        print(f"Inverting bin {idx} ...")
        img, score = invert_direction(model, dirs[idx], tr, device=DEVICE,
                                      image_size=IMAGE_SIZE, steps=INVERT_STEPS, lr=LR,
                                      tv_weight=TV_WEIGHT, l2_weight=L2_WEIGHT, restarts=RESTARTS)
        images.append(img)
        scores.append(score)
        print(f" -> score {score:.4f}")

    # optionally show class histogram for each bin in titles
    class_names = load_class_names(DATA_ROOT)
    titles = []
    for i in strongest:
        hist = hists[i]
        if hist is None:
            titles.append("empty")
        else:
            topk = np.argsort(hist)[-1:][::-1]
            names = [class_names[int(t)] for t in topk]
            titles.append(", ".join(names))

    # visualize grid
    print("Visualizing final grid...")
    visualize_grid(images, grid_size=GRID_SIZE, figsize=(GRID_SIZE*4, GRID_SIZE*4), titles=titles)

if __name__ == "__main__":
    main()
