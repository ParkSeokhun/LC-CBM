"""Quick start: LC-CBM vs. a hard CBM on a small version of the correlated-concept synthetic data, on the CPU.

    python examples/quickstart.py          # a few minutes on a laptop CPU, no data download

It generates 6,000 samples of the SCBM synthetic benchmark (1,500 inputs, 100 correlated binary concepts, binary
target), trains a hard CBM and an LC-CBM with the same encoder and protocol, and then intervenes on concepts in
random order. After revealing concepts c_S, the CBM only overwrites them, while LC-CBM updates the posterior over its
latent classes by exact Bayes' rule and therefore also corrects the concepts it has not seen:

    p(k | x, c_S) ∝ pi_k(x) prod_{j in S} Bern(c_j ; sigmoid(mu_j(x) + b_kj))
    p(c_j = 1 | x, c_S) = sum_k p(k | x, c_S) sigmoid(mu_j(x) + b_kj)

The full experiments (GPU) are run with run.sh, see the README.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)
from cbm import ConceptModel, em_bernoulli_mixture, log_bern  # noqa: E402
from synthetic_dataset import generate_synthetic_data_correlated_c  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(max(1, os.cpu_count() // 2))

# ---------------------------------------------------------------- data
X, c, y = generate_synthetic_data_correlated_c(p=1500, n=6000, k=100, seed=42)
X, c, y = (torch.tensor(X, dtype=torch.float32), torch.tensor(c, dtype=torch.float32),
           torch.tensor(y[:, 0], dtype=torch.long))
perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
tr, te = perm[:4800], perm[4800:]
print(f"train {len(tr)}, test {len(te)} samples; {X.shape[1]} inputs, {c.shape[1]} concepts")


def fit(ctype, epochs=40, K=50):
    model = ConceptModel("synth", ctype, n_mix=K, M=20, M_mix=4, epochs=epochs, mixform="shift")
    if ctype == "mix":  # initialise the latent-class profiles b by EM on the training concepts
        lw, pk, _ = em_bernoulli_mixture(c[tr], K, iters=100, restarts=2)
        with torch.no_grad():
            model.pi.bias.copy_(lw); model.pi.weight.mul_(0.1)
            model.b.copy_(torch.logit(pk.clamp(1e-3, 1 - 1e-3)))
            model.mu.bias.zero_(); model.mu.weight.mul_(0.1)
    gb = [p for n, p in model.named_parameters() if n == "b"]
    rest = [p for n, p in model.named_parameters() if n != "b"]
    opt = torch.optim.Adam([{"params": rest}, {"params": gb, "lr": 1e-3}], lr=1e-4)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(len(tr)).split(64):
            i = tr[idx]
            ylp, cnll, reg, _, _ = model.forward_train_from_h(model.features(X[i]), c[i], ep)
            # target loss + concept NLL (alpha = 1) + auxiliary head on the true concepts (as in train.py --aux_head 1)
            loss = F.nll_loss(ylp, y[i]) + cnll.mean() + reg + F.nll_loss(model.y_logprob(c[i].unsqueeze(1)), y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


@torch.no_grad()
def intervention_curve(model, steps=(0, 5, 10, 20, 40, 60, 100), M=50, seed=0):
    """Concept / target accuracy on the test set after revealing n random concepts (same order for all models)."""
    g = torch.Generator().manual_seed(seed)
    order = torch.stack([torch.randperm(c.shape[1], generator=g) for _ in range(len(te))])
    P = model.params(model.features(X[te]))
    ct, yt = c[te], y[te]
    out = []
    for n in steps:
        mask = torch.zeros_like(ct, dtype=torch.bool)
        mask.scatter_(1, order[:, :n], True)
        if model.ctype == "cbm":
            pk = torch.sigmoid(P["mu"])
            marg = torch.where(mask, ct, pk)
            samp = torch.bernoulli(marg.unsqueeze(1).expand(-1, M, -1))
        else:  # exact posterior over latent classes given the revealed concepts
            mu, logpi = P["mu"], P["logpi"]
            post = torch.softmax(logpi + (log_bern(mu, ct.unsqueeze(1)) * mask.unsqueeze(1)).sum(-1), -1)
            pk = torch.sigmoid(mu)
            marg = torch.where(mask, ct, (post.unsqueeze(-1) * pk).sum(1))
            k = torch.multinomial(post, M, replacement=True)
            samp = torch.bernoulli(pk.gather(1, k.unsqueeze(-1).expand(-1, -1, ct.shape[1])))
            samp = torch.where(mask.unsqueeze(1), ct.unsqueeze(1), samp)
        c_acc = ((marg > 0.5).float() == ct).float().mean().item()
        y_acc = (model.y_logprob(samp).argmax(-1) == yt).float().mean().item()
        out.append((n, c_acc, y_acc))
    return out


curves = {}
for name, ctype in [("Hard CBM", "cbm"), ("LC-CBM", "mix")]:
    print(f"training {name} ...", flush=True)
    curves[name] = intervention_curve(fit(ctype))

print("\nrandom interventions: concept acc. / target acc. (%) after revealing n of 100 concepts")
print(f"{'n':>5}" + "".join(f"{nm:>22}" for nm in curves))
for r in range(len(curves["LC-CBM"])):
    n = curves["LC-CBM"][r][0]
    print(f"{n:>5}" + "".join(f"{100 * cv[r][1]:>12.1f} / {100 * cv[r][2]:5.1f}" for cv in curves.values()))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("\n(matplotlib not installed: skipping the plot)")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
for nm, cv in curves.items():
    a = np.array(cv)
    ax[0].plot(a[:, 0], 100 * a[:, 1], "o-", label=nm)
    ax[1].plot(a[:, 0], 100 * a[:, 2], "o-", label=nm)
ax[0].set(xlabel="# intervened concepts", ylabel="concept acc. (%)")
ax[1].set(xlabel="# intervened concepts", ylabel="target acc. (%)")
ax[0].legend()
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quickstart_interventions.png")
fig.savefig(out, dpi=120)
print(f"\nsaved {out}")
