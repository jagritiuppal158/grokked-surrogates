"""Training signals logged at every eval step (Person A): NMSE, weight norm, effective rank."""
import torch


def nmse(pred, y):
    """Normalised MSE per replicate. pred,y: (R,n). 1.0 = no better than predicting the mean."""
    return ((pred - y) ** 2).mean(1) / y.var(1, unbiased=False).clamp_min(1e-30)


def effective_rank(model):
    """exp(entropy of normalised singular values), averaged over hidden->hidden layers. Shape (R,).

    ~1 means the layer is nearly rank-1; ~width means it uses all directions. Grokking is
    often accompanied by a drop in effective rank, so we log it.
    """
    ranks = []
    for W in list(model.W)[1:-1]:
        s = torch.linalg.svdvals(W.detach().float())                 # (R, min(in,out))
        p = s / s.sum(1, keepdim=True).clamp_min(1e-30)
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(1)
        ranks.append(torch.exp(ent))
    if not ranks:                                                      # depth 1: no hidden->hidden layer
        return torch.ones(model.R)
    return torch.stack(ranks).mean(0)
