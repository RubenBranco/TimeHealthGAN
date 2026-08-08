"""HealthGym V1 (Kuo et al. 2022, Scientific Data) — WGAN-GP.

Ported near-verbatim from
  Health_Gym_AI/Blogs/Blogs003_HandsOn(HealthGymV1)/2025_09_23_WganGp_Example.ipynb

Original names are kept deliberately (Execute_C003, Execute_D004,
Hyper00N_*) so this file can be diffed against the blog notebook. Do not
rename, reformat or add type hints.

Every departure is marked inline as `# DEVIATION D<n>` and recorded in
docs/healthgym-baseline-deviations.md.
"""

# ========================
# Standard Library
# ========================
import os
import random
import itertools
from copy import deepcopy
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

# ========================
# Core Scientific Stack
# ========================
import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype
from scipy import stats
from scipy.special import boxcox as sp_boxcox

# ========================
# Machine Learning Utilities
# ========================
from sklearn.model_selection import train_test_split

# ========================
# Deep Learning (PyTorch)
# ========================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import autograd
from torch.utils.data import DataLoader, TensorDataset


# ========================
# Fit Box–Cox parameters
# ========================
def compute_boxcox_params(
    df: pd.DataFrame,
    columns: List[str] = ("VL", "CD4"),
    eps: float = 1e-3,
) -> Dict[str, dict]:
    """
    Fit Box–Cox λ per column on (x + eps), and store min/range of the
    transformed values for later [0,1] scaling.
    """
    params: Dict[str, dict] = {}
    for col in columns:
        x = df[col].dropna().astype(float).to_numpy()
        x = x + eps  # ensure positivity

        # Handle empty/degenerate columns safely
        if x.size == 0 or not np.all(np.isfinite(x)) or np.min(x) <= 0 or np.ptp(x) == 0:
            params[col] = {"lambda": 1.0, "min": 0.0, "range": 1.0, "eps": eps}
            continue

        bc, lam = stats.boxcox(x)  # returns transformed values + MLE λ
        bc_min = float(np.min(bc))
        bc_rng = float(np.max(bc) - bc_min) or 1.0  # avoid zero range

        params[col] = {"lambda": float(lam), "min": bc_min, "range": bc_rng, "eps": eps}
    return params


# ========================
# Box–Cox + Min–Max → [0,1]
# ========================
def apply_boxcox_minmax_transform(
    df: pd.DataFrame,
    params: Dict[str, dict],
    columns: List[str] = ("VL", "CD4"),
) -> pd.DataFrame:
    """
    Apply Box–Cox with fitted λ, then scale to [0,1] via stored min/range.
    NaNs are preserved.
    """
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        p = params[col]
        mask = out[col].notna().to_numpy()
        if not mask.any():
            continue

        x = out.loc[mask, col].astype(float).to_numpy() + p["eps"]
        bc = sp_boxcox(x, p["lambda"])  # fixed-λ forward transform
        scaled = (bc - p["min"]) / p["range"]
        out.loc[mask, col] = scaled
    return out


# ========================
# Inverse Box–Cox (Torch)
# ========================
def inverse_boxcox_torch(bc: torch.Tensor, lmbda: float, eps: float = 1e-3) -> torch.Tensor:
    """
    Invert Box–Cox (on Box–Coxed values) to original x (minus eps shift).
    """
    if lmbda == 0.0:
        return torch.exp(bc) - eps
    base = torch.clamp(lmbda * bc + 1.0, min=1e-12)  # numeric safety
    return torch.pow(base, 1.0 / lmbda) - eps


# Embedding sizes policy
EMB_SIZE_FOR = {
    "real": lambda k: 1,     # passthrough
    "bin":  lambda k: 2,     # small embedding for binary
    "cat":  lambda k: 4,     # fixed 4-dim for multiclass
}

def build_dtype(real_cols, cat_sizes, emb_policy=EMB_SIZE_FOR, start_idx=0):
    rows = []
    idx = start_idx
    i = 0

    # Reals
    for name in real_cols:
        k = 1
        emb = emb_policy["real"](k)
        rows.append([i, name, "real", k, emb, idx, idx + k])
        idx += k; i += 1

    # Categorical (emit num_classes one-hot dims)
    for name, k in cat_sizes.items():
        ftype = "bin" if k == 2 else "cat"
        emb = emb_policy[ftype](k)
        rows.append([i, name, ftype, k, emb, idx, idx + k])
        idx += k; i += 1

    dtype = pd.DataFrame(rows, columns=[
        "index", "name", "type", "num_classes",
        "embedding_size", "index_start", "index_end"
    ])
    return dtype

def validate_dtype(dtype: pd.DataFrame, expected_total=None):
    d = dtype.sort_values("index").reset_index(drop=True)
    # contiguous spans
    starts = d["index_start"].to_numpy()
    ends   = d["index_end"].to_numpy()
    assert np.all(starts[1:] == ends[:-1]), "Spans must be contiguous"
    # monotonic & positive widths
    assert np.all(ends > starts), "Each span must have positive width"
    # total width
    total = int(ends[-1])
    if expected_total is not None:
        assert total == expected_total, f"Total dims {total} != expected {expected_total}"
    return total

def expand_feature_names(dtype: pd.DataFrame):
    names = []
    for _, r in dtype.iterrows():
        if r["type"] == "real":
            names.append(r["name"])
        else:
            k = int(r["num_classes"])
            names.extend([f"{r['name']}_{j}" for j in range(k)])
    return names


from typing import Tuple, Optional
def Execute_C003(
    df: pd.DataFrame,
    batch_size: int,
    cur_len: int = 10,
    drop_incomplete: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tuple[DataLoader, torch.Tensor]:
    x_np = df.to_numpy(dtype=np.float32, copy=False)
    n_rows, feats_len = x_np.shape

    if n_rows < cur_len:
        raise ValueError(f"Not enough rows ({n_rows}) for a sequence of length {cur_len}.")

    remainder = n_rows % cur_len
    if remainder != 0:
        if drop_incomplete:
            n_rows = n_rows - remainder
            x_np = x_np[:n_rows]
        else:
            raise ValueError(f"{n_rows} rows not divisible by cur_len={cur_len}.")

    n_seq = n_rows // cur_len
    x_np = x_np.reshape(n_seq, cur_len, feats_len)

    x_t = torch.from_numpy(x_np)  # [n_seq, cur_len, feats]
    lengths = torch.full((n_seq,), cur_len, dtype=torch.long)
    dataset = TensorDataset(x_t, lengths)

    trn_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )

    all_batches = [xb for xb, _ in trn_loader]
    all_trainable = torch.cat(all_batches, dim=0)

    return trn_loader, all_trainable


def correlation(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:

    # Flatten samples, keep features
    f = x.shape[-1]
    x = x.reshape(-1, f).to(dtype=torch.float32)

    n = x.shape[0]
    if n < 2:
        return torch.eye(f, dtype=x.dtype, device=x.device)

    # Center
    x = x - x.mean(dim=0, keepdim=True)

    # Standardize with sample std (unbiased=True)
    std = x.std(dim=0, unbiased=True)
    # Avoid div-by-zero for constant columns
    std = torch.where(std < eps, torch.ones_like(std), std)
    x = x / std

    # Pearson correlation = (X^T X) / (n - 1)
    corr = (x.transpose(0, 1) @ x) / (n - 1)

    # Clamp tiny numerical drift, enforce diag = 1
    corr = corr.clamp(min=-1.0, max=1.0)
    corr.fill_diagonal_(1.0)
    return corr


class MyLSTM(nn.Module):
    def __init__(self, ID, HD):
        super().__init__()
        self.ID = ID
        self.HD = HD
        self.i2h = nn.Linear(ID, HD * 4)
        self.h2h = nn.Linear(HD, HD * 4)

    def forward(self, x0):
        Q_k = torch.zeros(x0.shape[0], self.HD, device=x0.device)
        S_k = torch.zeros(x0.shape[0], self.HD, device=x0.device)
        Q_all = []
        for t in range(x0.shape[1]):
            X_k = x0[:, t, :]
            F_i, I_i, A_i, O_i = self.i2h(X_k).chunk(4, dim=1)
            F_h, I_h, A_h, O_h = self.h2h(Q_k).chunk(4, dim=1)
            F_k = torch.sigmoid(F_i + F_h)
            I_k = torch.sigmoid(I_i + I_h)
            A_k = torch.tanh(A_i + A_h)
            O_k = torch.sigmoid(O_i + O_h)
            S_k = F_k * S_k + I_k * A_k
            Q_k = O_k * torch.tanh(S_k)
            Q_all.append(Q_k.unsqueeze(1))
        Q_all = torch.cat(Q_all, dim=1)
        return Q_all, (Q_k, S_k)


class Generator(nn.Module):
    def __init__(self, Hyper006_ID, Hyper007_HD, data_types):
        super().__init__()
        ID, HD = Hyper006_ID, Hyper007_HD
        self.rnn_f = MyLSTM(ID, HD)
        self.rnn_r = MyLSTM(ID, HD)
        self.linear1 = nn.Linear(2 * HD, HD)
        self.linear2 = nn.Linear(HD, HD)
        self.linear3 = nn.Linear(HD, max(data_types["index_end"]))
        self.leakyReLU = nn.LeakyReLU(0.1)
        self.output_activations = []
        max_real = max(data_types.loc[data_types["type"] == "real", "index_end"])
        self.output_activations.append(lambda x: torch.sigmoid(x[..., 0:max_real]))
        for _, row in data_types.iterrows():
            if row["type"] != "real":
                idxs, idxe = row["index_start"], row["index_end"]
                self.output_activations.append(
                    lambda x, idxs=idxs, idxe=idxe: torch.softmax(x[..., idxs:idxe], dim=-1)
                )

    def forward(self, x0):
        x1_f, _ = self.rnn_f(x0)
        x1_r, _ = self.rnn_r(x0.flip(dims=[1]))
        x1 = torch.cat((x1_f, x1_r), dim=2)
        x2 = self.leakyReLU(self.linear1(x1))
        x3 = self.leakyReLU(self.linear2(x2))
        x4 = self.linear3(x3)
        x_list = [f(x4) for f in self.output_activations]
        return torch.cat(x_list, dim=-1)


class Discriminator(nn.Module):
    def __init__(self, Hyper007_HD, data_types):
        super().__init__()
        HD, OD = Hyper007_HD, 1
        self.max_real = max(data_types.loc[data_types["type"] == "real", "index_end"])
        self.embedding_layers = nn.ModuleList()
        self.soft_embedding = []
        for _, row in data_types.iterrows():
            if row["type"] != "real":
                self.embedding_layers.append(nn.Embedding(row["num_classes"], row["embedding_size"]))
                idxs, idxe = row["index_start"], row["index_end"]
                self.soft_embedding.append(
                    lambda x, W, idxs=idxs, idxe=idxe: x[..., idxs:idxe] @ W
                )
        self.linear1 = nn.Linear(sum(data_types["embedding_size"]), HD)
        self.linear2 = nn.Linear(HD, HD)
        self.rnn_f = MyLSTM(HD, HD)
        self.rnn_r = MyLSTM(HD, HD)
        self.linear3 = nn.Linear(2 * HD, OD)
        self.leakyReLU = nn.LeakyReLU(0.1)

    def forward(self, x0):
        x_list = [x0[..., :self.max_real]] + [
            f(x0, emb.weight) for f, emb in zip(self.soft_embedding, self.embedding_layers)
        ]
        x1 = torch.cat(x_list, dim=-1)
        x2 = self.leakyReLU(self.linear1(x1))
        x3 = self.leakyReLU(self.linear2(x2))
        _, (x4_f, _) = self.rnn_f(x3)
        _, (x4_r, _) = self.rnn_r(x3.flip(dims=[1]))
        x4 = torch.cat((x4_f, x4_r), dim=1)
        return self.linear3(x4)


def LoadPreTrain(content=[False, 'G_SD', 'D_SD', 0]):
    if content[0]:
        G_SD = torch.load(content[1])
        D_SD = torch.load(content[2])
        return G_SD, D_SD
    return 0, 0


class Execute_D004:
    def __init__(self,
                 Hyper001_BatchSize, Hyper002_Epochs,
                 Hyper003_G_iter, Hyper004_GP_Lambda, Hyper005_C_Lambda,
                 Hyper006_ID, Hyper007_HD,
                 Hyper008_LR, Hyper009_Betas,
                 data_types,
                 correlation_real,
                 continue_info=[False, 'G_SD', 'D_SD', 0],
                 device=None):   # DEVIATION D6: added keyword, HealthGym hardcoded .cuda()
        super().__init__()
        self.batch_size = Hyper001_BatchSize
        self.epochs = Hyper002_Epochs
        self.G_iter = Hyper003_G_iter
        self.gp_weight = Hyper004_GP_Lambda
        self.c_weight = Hyper005_C_Lambda
        self.ID = Hyper006_ID
        self.HD = Hyper007_HD
        self.lr = Hyper008_LR
        self.betas = Hyper009_Betas
        self.device = torch.device(device) if device is not None else torch.device(  # DEVIATION D6
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.correlation_real = correlation_real.to(self.device)   # DEVIATION D6 (was .cuda())
        self.CUDA = self.device.type == "cuda"                     # DEVIATION D6
        self.G = Generator(Hyper006_ID, Hyper007_HD, data_types).to(self.device)   # DEVIATION D6
        self.D = Discriminator(Hyper007_HD, data_types).to(self.device)            # DEVIATION D6
        G_SD, D_SD = LoadPreTrain(continue_info)
        if G_SD != 0:
            self.G.load_state_dict(G_SD)
            self.D.load_state_dict(D_SD)
            self.PreviousEpoch = continue_info[3]
        else:
            self.PreviousEpoch = 0
        self.D_opt = optim.Adam(self.D.parameters(), lr=self.lr, betas=self.betas)
        self.G_opt = optim.Adam(self.G.parameters(), lr=self.lr, betas=self.betas)

    def generate_data(self, seq_len, num_samples=None):
        if num_samples is None:
            num_samples = self.batch_size
        z = torch.rand((num_samples, seq_len, self.ID)).to(self.device)  # DEVIATION D6
        return self.G(z)

    def _critic_train_iteration(self, data_real):
        data_fake = self.generate_data(data_real.shape[1], data_real.shape[0])
        D_real = self.D(data_real)
        D_fake = self.D(data_fake)
        if self.CUDA:   # DEVIATION D6
            with torch.backends.cudnn.flags(enabled=False):
                gradient_penalty = self._gradient_penalty(data_real, data_fake)
        else:
            gradient_penalty = self._gradient_penalty(data_real, data_fake)
        self.D_opt.zero_grad()
        D_loss = D_fake.mean() - D_real.mean() + gradient_penalty
        D_loss.backward()
        self.D_opt.step()
        return D_loss.item(), gradient_penalty.item(), D_real.mean().item(), D_fake.mean().item()

    def _generator_train_iteration(self, seq_len):
        data_fake = self.generate_data(seq_len)
        D_fake = self.D(data_fake)
        corr_loss = self._correlation_loss(data_fake)
        self.G_opt.zero_grad()
        G_loss = -D_fake.mean() + self.c_weight * corr_loss
        G_loss.backward()
        self.G_opt.step()
        return G_loss.item(), corr_loss.item()

    def _correlation_loss(self, data_fake):
        correlation_fake = correlation(data_fake)
        criterion = nn.L1Loss(reduction="mean")
        temp = torch.rand_like(correlation_fake)
        temp_fake = torch.min(temp, torch.abs(correlation_fake))
        temp_real = torch.min(temp, torch.abs(self.correlation_real))
        correlation_fake = temp_fake * torch.sign(correlation_fake)
        correlation_real = temp_real * torch.sign(self.correlation_real)
        return criterion(correlation_fake, correlation_real)

    def _gradient_penalty(self, data_real, data_fake):
        cur_batch = data_real.shape[0]   # DEVIATION D4: was self.batch_size, wrong for partial batches
        alpha = torch.rand((cur_batch, 1, 1)).to(self.device).expand_as(data_real)
        interpolated = alpha * data_real + (1 - alpha) * data_fake
        prob_interpolated = self.D(interpolated)
        gradients = autograd.grad(
            outputs=prob_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(prob_interpolated).to(self.device),  # DEVIATION D6
            create_graph=True,
            retain_graph=True,
        )[0]
        gradients = gradients.view(cur_batch, -1)   # DEVIATION D4
        gradients_norm = torch.sqrt(torch.sum(gradients ** 2, dim=1) + 1e-12)
        return self.gp_weight * ((gradients_norm - 1) ** 2).mean()

    def train(self, All_loader, max_generator_steps=None):   # DEVIATION D5
        All_Length = sorted(All_loader.keys())
        self.generator_steps = getattr(self, "generator_steps", 0)   # DEVIATION D5
        for epoch in range(self.epochs - self.PreviousEpoch):
            for Cur_Len in All_Length:
                Cur_loader = All_loader[Cur_Len]
                for batch_idx, (data_real, _) in enumerate(Cur_loader):
                    data_real = data_real.to(self.device)   # DEVIATION D6
                    for _ in range(self.G_iter):
                        D_Loss, GP, D_real_mean, D_fake_mean = self._critic_train_iteration(data_real)
                    G_Loss, Corr_Loss = self._generator_train_iteration(seq_len=Cur_Len)
                    self.generator_steps += 1   # DEVIATION D5
                    report_every = max(1, round(len(Cur_loader) / 5))   # DEVIATION D7
                    if (np.mod(batch_idx + 1, report_every) == 0) or \
                       (batch_idx + 1 == len(Cur_loader)):
                        print(f"[Epoch {self.PreviousEpoch + epoch + 1}] "
                              f"L={Cur_Len} step {batch_idx + 1}/{len(Cur_loader)} | "
                              f"D_loss={D_Loss:.4f} GP={GP:.4f} "
                              f"D_real={D_real_mean:.4f} D_fake={D_fake_mean:.4f} | "
                              f"G_loss={G_Loss:.4f} Corr={Corr_Loss:.4f}")
                    if max_generator_steps is not None and \
                       self.generator_steps >= max_generator_steps:   # DEVIATION D5
                        return self.generator_steps
        return self.generator_steps   # DEVIATION D5
