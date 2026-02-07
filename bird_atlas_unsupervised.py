# -*- coding: utf-8 -*-
"""
Created on Thu Jan  8 13:31:36 2026

@author: frank
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import umap
import matplotlib.pyplot as plt


class BirdDataset(Dataset):
    def __init__(self, image_root):
        self.image_paths = []

        for root, _, files in os.walk(image_root):
            for f in files:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.image_paths.append(os.path.join(root, f))

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {image_root}")

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = nn.Conv2d(3, 16, 3, stride=2, padding=1)
        self.enc2 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.enc3 = nn.Conv2d(32, 64, 3, stride=2, padding=1)

        # Decoder
        self.dec1 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)
        self.dec2 = nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1)
        self.dec3 = nn.ConvTranspose2d(16, 3, 3, stride=2, padding=1, output_padding=1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def encode(self, x):
        x = self.relu(self.enc1(x))
        x = self.relu(self.enc2(x))
        x = self.relu(self.enc3(x))
        return x

    def decode(self, x):
        x = self.relu(self.dec1(x))
        x = self.relu(self.dec2(x))
        x = self.sigmoid(self.dec3(x))
        return x

    def forward(self, x):
        return self.decode(self.encode(x))


def train(model, dataloader, device, epochs=15):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        total_loss = 0.0
        for x in dataloader:
            x = x.to(device)
            recon = model(x)
            loss = loss_fn(recon, x)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}, loss = {total_loss / len(dataloader):.4f}")


def collect_activations(model, dataloader, device):
    activations = []
    patches = []

    def hook(module, input, output):
        activations.append(output.detach().cpu())

    handle = model.enc2.register_forward_hook(hook)

    with torch.no_grad():
        for x in dataloader:
            x = x.to(device)
            _ = model(x)
            patches.append(x.cpu())

    handle.remove()

    activations = torch.cat(activations)
    patches = torch.cat(patches)

    return activations, patches


def build_atlas(
    activations,
    patches,
    patch_size=32,
    topk_per_image=10,
    max_samples=1000
):
    B, C, H, W = activations.shape
    img_size = patches.shape[-1]

    samples = []
    image_patches = []

    for b in range(B):
        flat = activations[b].reshape(-1)
        k = min(topk_per_image, flat.numel())
        top_idx = torch.topk(flat, k).indices

        for idx in top_idx:
            if len(samples) >= max_samples:
                break

            idx = idx.item()
            c = idx // (H * W)
            hw = idx % (H * W)
            h = hw // W
            w = hw % W

            samples.append(activations[b, c, h, w].item())

            ph = int(h * img_size / H)
            pw = int(w * img_size / W)

            ph = min(max(ph, 0), img_size - patch_size)
            pw = min(max(pw, 0), img_size - patch_size)

            crop = patches[b, :, ph:ph + patch_size, pw:pw + patch_size]
            image_patches.append(crop)

        if len(samples) >= max_samples:
            break

    samples = np.array(samples).reshape(-1, 1)
    return samples, image_patches


def visualize(samples, image_patches):
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1)
    emb = reducer.fit_transform(samples)

    plt.figure(figsize=(8, 8))
    plt.scatter(emb[:, 0], emb[:, 1], s=5)
    plt.title("Activation Atlas (UMAP)")
    plt.show()

    fig, axs = plt.subplots(4, 4, figsize=(6, 6))
    for ax, patch in zip(axs.flatten(), image_patches[:16]):
        ax.imshow(patch.permute(1, 2, 0))
        ax.axis("off")
    plt.show()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve dataset path relative to this file
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    CUB_IMAGES = os.path.join(BASE_DIR, "CUB_200_2011", "images")

    dataset = BirdDataset(CUB_IMAGES)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = Autoencoder()
    train(model, loader, device)

    activations, patches = collect_activations(model, loader, device)
    samples, image_patches = build_atlas(activations, patches)

    visualize(samples, image_patches)


if __name__ == "__main__":
    main()
