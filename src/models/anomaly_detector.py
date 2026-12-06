"""
anomaly_detector.py

One-class anomaly detectors on a frozen pretrained backbone, implemented
directly in PyTorch:

* **PatchCore** (Roth et al., CVPR 2022): locally aware patch features from
  WideResNet-50 layer2+layer3, a greedy k-center coreset memory bank of
  defect-free patches, nearest-neighbour patch scores, and the paper's
  image-score reweighting.
* **PaDiM** (Defard et al., ICPR 2021): per-position multivariate Gaussian over
  a random channel subset, Mahalanobis-distance scores. Used as a secondary
  comparison (Week 2 method selection).

Both are fitted only on `train/good` images. Besides image scores and pixel
anomaly maps, `predict` also returns **per-image defect embeddings** pooled from
the same patch-feature space; these are the inputs to Layer 2 root-cause
clustering (`src/clustering/`).

Embedding modes (all D-dimensional, D = patch feature dim):

* ``global``            — mean of all patch features (baseline: dominated by background)
* ``anomaly_weighted``  — patch features weighted by how anomalous each patch is
* ``topk_patches``      — mean of the k most anomalous patch features
* ``residual_topk``     — mean of (patch feature − its nearest normal reference)
                          over the k most anomalous patches: *how* the patch deviates
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.backbone import FeatureExtractor

EMBEDDING_MODES = ("global", "anomaly_weighted", "topk_patches", "residual_topk")


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Prediction:
    """Everything the downstream layers need from one scored split."""

    image_scores: np.ndarray  # [N]
    anomaly_maps: np.ndarray  # [N, H, W] float16
    masks: np.ndarray  # [N, H, W] bool
    labels: np.ndarray  # [N] 0/1
    defect_types: np.ndarray  # [N] str
    image_paths: np.ndarray  # [N] str
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)  # mode -> [N, D]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp file, then rename: a crash or power-off mid-save can
        # never leave a truncated cache file behind.
        tmp = path.with_name(path.stem + ".partial.npz")
        np.savez_compressed(
            tmp,
            image_scores=self.image_scores,
            anomaly_maps=self.anomaly_maps,
            masks=self.masks,
            labels=self.labels,
            defect_types=self.defect_types.astype(str),
            image_paths=self.image_paths.astype(str),
            **{f"emb_{k}": v for k, v in self.embeddings.items()},
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> "Prediction":
        z = np.load(path, allow_pickle=False)
        emb = {k[4:]: z[k] for k in z.files if k.startswith("emb_")}
        return cls(
            image_scores=z["image_scores"],
            anomaly_maps=z["anomaly_maps"],
            masks=z["masks"],
            labels=z["labels"],
            defect_types=z["defect_types"],
            image_paths=z["image_paths"],
            embeddings=emb,
        )

    def subset(self, idx: np.ndarray) -> "Prediction":
        return Prediction(
            self.image_scores[idx],
            self.anomaly_maps[idx],
            self.masks[idx],
            self.labels[idx],
            self.defect_types[idx],
            self.image_paths[idx],
            {k: v[idx] for k, v in self.embeddings.items()},
        )


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def gaussian_blur(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable gaussian blur of [N, 1, H, W] maps (reflect padding)."""
    if sigma <= 0:
        return maps
    radius = int(math.ceil(4 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=maps.dtype, device=maps.device)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = k / k.sum()
    maps = F.pad(maps, (radius, radius, radius, radius), mode="reflect")
    maps = F.conv2d(maps, k.view(1, 1, 1, -1))
    return F.conv2d(maps, k.view(1, 1, -1, 1))


def pooled_embeddings(
    patches: torch.Tensor,
    scores: torch.Tensor,
    reference: torch.Tensor,
    topk: int,
) -> dict[str, torch.Tensor]:
    """Per-image embeddings from patch features.

    patches, reference: [B, P, D]; scores: [B, P] (higher = more anomalous).
    """
    k = max(1, min(topk, patches.shape[1]))
    top_idx = scores.topk(k, dim=1).indices  # [B, k]
    gather = top_idx[..., None].expand(-1, -1, patches.shape[-1])
    top_patches = patches.gather(1, gather)
    top_resid = top_patches - reference.gather(1, gather)

    # Weight = how far above the image's own median a patch scores (scale-free).
    w = (scores - scores.median(dim=1, keepdim=True).values).clamp_min(0)
    w = torch.where(w.sum(1, keepdim=True) > 0, w, torch.ones_like(w))
    w = w / w.sum(1, keepdim=True)

    return {
        "global": patches.mean(1),
        "anomaly_weighted": (w[..., None] * patches).sum(1),
        "topk_patches": top_patches.mean(1),
        "residual_topk": top_resid.mean(1),
    }


def greedy_coreset(
    features: torch.Tensor, ratio: float, projection_dim: int = 128, seed: int = 0
) -> torch.Tensor:
    """Indices of a greedy k-center coreset (PatchCore Alg. 1) on a random projection."""
    n = features.shape[0]
    m = max(1, int(round(n * ratio)))
    if m >= n:
        return torch.arange(n, device=features.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if projection_dim and projection_dim < features.shape[1]:
        proj = torch.randn(features.shape[1], projection_dim, generator=gen) / math.sqrt(
            projection_dim
        )
        z = features @ proj.to(features.device, features.dtype)
    else:
        z = features
    selected = torch.empty(m, dtype=torch.long, device=features.device)
    selected[0] = int(torch.randint(n, (1,), generator=gen))
    min_d = torch.linalg.vector_norm(z - z[selected[0]], dim=1)
    for i in range(1, m):
        nxt = int(torch.argmax(min_d))
        selected[i] = nxt
        min_d = torch.minimum(min_d, torch.linalg.vector_norm(z - z[nxt], dim=1))
    return selected


def nearest_neighbors(
    queries: torch.Tensor, bank: torch.Tensor, k: int = 1, chunk: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """k nearest bank rows for each query (euclidean), chunked over the bank."""
    best_d = torch.full((queries.shape[0], k), float("inf"), device=queries.device)
    best_i = torch.zeros((queries.shape[0], k), dtype=torch.long, device=queries.device)
    for start in range(0, bank.shape[0], chunk):
        d = torch.cdist(queries, bank[start : start + chunk])
        kk = min(k, d.shape[1])
        dv, di = d.topk(kk, dim=1, largest=False)
        cat_d = torch.cat([best_d, dv], 1)
        cat_i = torch.cat([best_i, di + start], 1)
        order = cat_d.topk(k, dim=1, largest=False).indices
        best_d, best_i = cat_d.gather(1, order), cat_i.gather(1, order)
    return best_d, best_i


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class AnomalyDetector:
    """Common fit/predict loop. Subclasses implement `_fit_features` / `_score_patches`."""

    name = "base"

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers=("layer2", "layer3"),
        pretrained: bool = True,
        blur_sigma: float = 4.0,
        topk: int = 10,
        device: str | torch.device | None = None,
        seed: int = 42,
    ):
        self.device = torch.device(device) if device else default_device()
        self.extractor = FeatureExtractor(backbone, layers, pretrained).to(self.device)
        self.blur_sigma = blur_sigma
        self.topk = topk
        self.seed = seed
        self.feature_hw: tuple[int, int] | None = None

    # -- feature map -> [B, P, D] patch features -------------------------------
    def _patch_features(self, images: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _fit_features(self, feats: torch.Tensor) -> None:
        raise NotImplementedError

    def _score_patches(
        self, feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (patch_scores [B,P], reference [B,P,D], image_scores [B])."""
        raise NotImplementedError

    def fit(self, loader: DataLoader, verbose: bool = True) -> "AnomalyDetector":
        chunks = []
        for batch in tqdm(loader, desc=f"{self.name}: fit", disable=not verbose):
            chunks.append(self._patch_features(batch["image"].to(self.device)).cpu())
        self._fit_features(torch.cat(chunks))
        return self

    @torch.no_grad()
    def predict(self, loader: DataLoader, verbose: bool = True) -> Prediction:
        scores, maps, masks, labels, dtypes, paths = [], [], [], [], [], []
        embs: dict[str, list[np.ndarray]] = {m: [] for m in EMBEDDING_MODES}
        for batch in tqdm(loader, desc=f"{self.name}: predict", disable=not verbose):
            images = batch["image"].to(self.device)
            feats = self._patch_features(images)
            patch_scores, reference, img_scores = self._score_patches(feats)

            h, w = self.feature_hw
            amap = patch_scores.view(-1, 1, h, w)
            amap = F.interpolate(amap, size=images.shape[-2:], mode="bilinear", align_corners=False)
            amap = gaussian_blur(amap, self.blur_sigma)[:, 0]

            for mode, e in pooled_embeddings(feats, patch_scores, reference, self.topk).items():
                embs[mode].append(e.cpu().numpy().astype(np.float32))
            scores.append(img_scores.cpu().numpy())
            maps.append(amap.cpu().numpy().astype(np.float16))
            masks.append(batch["mask"][:, 0].numpy() > 0.5)
            labels.append(np.asarray(batch["label"]))
            dtypes.extend(batch["defect_type"])
            paths.extend(batch["image_path"])
        return Prediction(
            image_scores=np.concatenate(scores).astype(np.float32),
            anomaly_maps=np.concatenate(maps),
            masks=np.concatenate(masks),
            labels=np.concatenate(labels).astype(np.int64),
            defect_types=np.asarray(dtypes),
            image_paths=np.asarray(paths),
            embeddings={k: np.concatenate(v) for k, v in embs.items()},
        )


# --------------------------------------------------------------------------- #
# PatchCore
# --------------------------------------------------------------------------- #
class PatchCore(AnomalyDetector):
    name = "patchcore"

    def __init__(
        self,
        patch_size: int = 3,
        feature_dim: int = 1024,
        coreset_ratio: float = 0.1,
        coreset_projection_dim: int = 128,
        num_neighbors: int = 9,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.feature_dim = feature_dim
        self.coreset_ratio = coreset_ratio
        self.coreset_projection_dim = coreset_projection_dim
        self.num_neighbors = num_neighbors
        self.memory_bank: torch.Tensor | None = None

    def _patch_features(self, images: torch.Tensor) -> torch.Tensor:
        fmaps = self.extractor(images)
        ref = fmaps[self.extractor.layers[0]]
        size = ref.shape[-2:]
        pool = torch.nn.AvgPool2d(self.patch_size, stride=1, padding=self.patch_size // 2)
        parts = []
        for layer in self.extractor.layers:
            f = pool(fmaps[layer])  # locally aware patch features
            if f.shape[-2:] != size:
                f = F.interpolate(f, size=size, mode="bilinear", align_corners=False)
            parts.append(f)
        f = torch.cat(parts, 1)  # [B, C, h, w]
        b, c, h, w = f.shape
        self.feature_hw = (h, w)
        f = f.permute(0, 2, 3, 1).reshape(b, h * w, c)
        if self.feature_dim and self.feature_dim < c:
            f = F.adaptive_avg_pool1d(f.reshape(-1, 1, c), self.feature_dim).reshape(b, h * w, -1)
        return f

    def _fit_features(self, feats: torch.Tensor) -> None:
        flat = feats.reshape(-1, feats.shape[-1]).to(self.device)
        idx = greedy_coreset(flat, self.coreset_ratio, self.coreset_projection_dim, self.seed)
        self.memory_bank = flat[idx].contiguous()

    def _score_patches(self, feats: torch.Tensor):
        if self.memory_bank is None:
            raise RuntimeError("PatchCore.fit() must be called before predict().")
        b, p, d = feats.shape
        q = feats.reshape(-1, d)
        dist, nn_idx = nearest_neighbors(q, self.memory_bank, k=1)
        patch_scores = dist[:, 0].view(b, p)
        reference = self.memory_bank[nn_idx[:, 0]].view(b, p, d)

        # Image score: max patch score, reweighted (Roth et al. eq. 7) by how
        # isolated the matched memory entry is among its own neighbours.
        max_s, arg = patch_scores.max(1)
        img_scores = max_s.clone()
        nb = min(self.num_neighbors, self.memory_bank.shape[0])
        if nb > 1:
            q_star = feats[torch.arange(b), arg]  # [B, D]
            m_star = reference[torch.arange(b), arg]
            _, nb_idx = nearest_neighbors(m_star, self.memory_bank, k=nb)
            d_nb = torch.linalg.vector_norm(
                q_star[:, None] - self.memory_bank[nb_idx], dim=-1
            )  # [B, nb]; d_nb[:,0] = distance to m* itself
            weight = 1 - torch.exp(max_s - torch.logsumexp(d_nb, dim=1))
            img_scores = weight * max_s
        return patch_scores, reference, img_scores

    def state_dict(self) -> dict:
        return {"memory_bank": self.memory_bank.cpu(), "feature_hw": self.feature_hw}

    def load_state_dict(self, state: dict) -> None:
        self.memory_bank = state["memory_bank"].to(self.device)
        self.feature_hw = tuple(state["feature_hw"])


# --------------------------------------------------------------------------- #
# PaDiM
# --------------------------------------------------------------------------- #
class PaDiM(AnomalyDetector):
    name = "padim"

    def __init__(self, reduced_dim: int = 200, eps: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        self.reduced_dim = reduced_dim
        self.eps = eps
        self.channel_idx: torch.Tensor | None = None
        self.mean: torch.Tensor | None = None
        self.inv_cov: torch.Tensor | None = None

    def _patch_features(self, images: torch.Tensor) -> torch.Tensor:
        fmaps = self.extractor(images)
        size = fmaps[self.extractor.layers[0]].shape[-2:]
        parts = [
            (
                F.interpolate(fmaps[layer], size=size, mode="nearest")
                if fmaps[layer].shape[-2:] != size
                else fmaps[layer]
            )
            for layer in self.extractor.layers
        ]
        f = torch.cat(parts, 1)
        b, c, h, w = f.shape
        self.feature_hw = (h, w)
        if self.channel_idx is None:
            gen = torch.Generator().manual_seed(self.seed)
            k = min(self.reduced_dim, c)
            self.channel_idx = torch.randperm(c, generator=gen)[:k].sort().values.to(f.device)
        f = f[:, self.channel_idx]
        return f.permute(0, 2, 3, 1).reshape(b, h * w, -1)

    def _fit_features(self, feats: torch.Tensor) -> None:
        x = feats.to(self.device).double()  # [N, P, D]
        n, p, d = x.shape
        self.mean = x.mean(0)  # [P, D]
        xc = x - self.mean
        cov = torch.einsum("npi,npj->pij", xc, xc) / max(n - 1, 1)
        cov = cov + self.eps * torch.eye(d, device=x.device, dtype=x.dtype)
        self.inv_cov = torch.linalg.inv(cov).float()
        self.mean = self.mean.float()

    def _score_patches(self, feats: torch.Tensor):
        if self.mean is None:
            raise RuntimeError("PaDiM.fit() must be called before predict().")
        delta = feats - self.mean[None]
        m = torch.einsum("bpi,pij,bpj->bp", delta, self.inv_cov, delta).clamp_min(0).sqrt()
        reference = self.mean[None].expand_as(feats)
        return m, reference, m.max(1).values


def build_detector(cfg: dict, device: str | None = None) -> AnomalyDetector:
    """Instantiate a detector from a loaded config dict (see configs/base_config.yaml)."""
    mcfg = cfg["model"]
    common = dict(
        backbone=mcfg.get("backbone", "wide_resnet50_2"),
        layers=tuple(mcfg.get("layers", ("layer2", "layer3"))),
        pretrained=mcfg.get("pretrained", True),
        topk=cfg.get("clustering", {}).get("topk", 10),
        device=device,
        seed=cfg.get("seed", 42),
    )
    method = mcfg.get("method", "patchcore")
    if method == "patchcore":
        pc = mcfg.get("patchcore", {})
        return PatchCore(
            patch_size=pc.get("patch_size", 3),
            feature_dim=pc.get("feature_dim", 1024),
            coreset_ratio=pc.get("coreset_ratio", 0.1),
            coreset_projection_dim=pc.get("coreset_projection_dim", 128),
            num_neighbors=pc.get("num_neighbors", 9),
            blur_sigma=pc.get("blur_sigma", 4.0),
            **common,
        )
    if method == "padim":
        pd_ = mcfg.get("padim", {})
        return PaDiM(reduced_dim=pd_.get("reduced_dim", 200), blur_sigma=4.0, **common)
    raise ValueError(f"Unknown method {method!r}")
