"""R independent MLPs trained side by side (one bmm per layer). Owner: Person A.

Replicate r only ever sees its own weights and its own data, so the R networks are
mathematically independent; batching is purely a speed trick.
"""
import math
import numpy as np
import torch

ACTS = {"tanh": torch.tanh, "silu": torch.nn.functional.silu}


def standardise(X, y, eps_rel=1e-12):
    """Own standardisation (float64) from TRAIN stats only.

    C's x_std adds +1e-12, which wipes out inputs whose true scale is < 1e-12
    (some SRSD variables are ~1e-29). Here the floor is relative, so a variable
    of scale 3e-29 is still mapped to unit scale. Constant columns map to 0.
    Returns (Xs, ys, stats) with stats = dict(x_mean, x_std, y_mean, y_std).
    """
    X = np.asarray(X, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    xm, xs = X.mean(0), X.std(0)
    xs = np.where(xs > eps_rel * (np.abs(xm) + 1e-300), xs, 1.0)
    ym, ys = float(y.mean()), float(y.std())
    ys = ys if ys > eps_rel * (abs(ym) + 1e-300) else 1.0
    return (X - xm) / xs, (y - ym) / ys, dict(x_mean=xm, x_std=xs, y_mean=ym, y_std=ys)


class BatchedMLP(torch.nn.Module):
    """width/depth MLP, R replicates. Input (R,n,d) or (n,d); output (R,n)."""

    def __init__(self, d_in, width=128, depth=3, act="tanh", alpha=1.0, seeds=(0,), device="cpu"):
        super().__init__()
        self.R, self.act = len(seeds), ACTS[act]
        # alpha: one init-scale per replicate (a scalar is broadcast). Same seed + different alpha = same init, rescaled.
        self.alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (self.R,)).copy()
        sizes = [d_in] + [width] * depth + [1]
        self.W = torch.nn.ParameterList(); self.b = torch.nn.ParameterList()
        for i in range(len(sizes) - 1):
            fi, fo = sizes[i], sizes[i + 1]
            Ws, bs = [], []
            for ri, s in enumerate(seeds):  # one generator per replicate => replicate r is reproducible alone
                g = torch.Generator().manual_seed(int(s) * 1000 + i)
                bound = math.sqrt(1.0 / fi)
                Ws.append((torch.rand(fi, fo, generator=g) * 2 - 1) * bound * float(self.alpha[ri]))
                bs.append(torch.zeros(1, fo))
            self.W.append(torch.nn.Parameter(torch.stack(Ws)))
            self.b.append(torch.nn.Parameter(torch.stack(bs)))
        self.to(device)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.R, -1, -1)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = torch.baddbmm(b, x, W)
            if i < len(self.W) - 1:
                x = self.act(x)
        return x.squeeze(-1)

    def weight_norm(self):
        """Per-replicate L2 norm over all parameters, shape (R,)."""
        sq = sum((p ** 2).flatten(1).sum(1) for p in self.parameters())
        return sq.sqrt()
