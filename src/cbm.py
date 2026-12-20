"""Concept bottleneck models with different concept-dependency structures.

ctype:
  cbm   : independent Bernoulli concepts (hard CBM, Koh et al. 2020)
  scbm  : logit-normal concepts, eta ~ N(mu(x), Sigma(x)) (Stochastic CBM, Vandenhirtz et al. 2024)
  mix   : latent-class (finite mixture of product-Bernoulli) concepts,
          p(c|x) = sum_k pi_k(x) prod_j Bern(c_j; sigmoid(eta_kj(x)))   [ours]
All share the same encoder and a linear head on hard (sampled) concepts.
soft=True (soft CBM, Koh et al. 2020): the head instead sees the marginal concept probabilities p(c_j=1|x)
(cbm: sigmoid(mu); scbm: MC mean of sigmoid(eta); mix: sum_k pi_k sigmoid(eta_kj), exact); interventions replace the
vector by the posterior marginals p(c_j=1|x,c_S) of each model's own strategy (revealed entries = 0/1).
"""
import math, os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import RelaxedBernoulli
from torchvision import models, transforms
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------- data
class CUB(torch.utils.data.Dataset):
    def __init__(self, split, train_aug, fname='cub'):
        d = np.load(f'{ROOT}/data/{fname}.npz')
        self.paths, self.y, self.c = d[split + '_paths'], d[split + '_y'], d[split + '_c']
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if train_aug:  # transforms of Koh et al. / SCBM
            self.tf = transforms.Compose([
                transforms.ColorJitter(brightness=32 / 255, saturation=(0.5, 1.5)),
                transforms.RandomResizedCrop(299), transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
        else:
            self.tf = transforms.Compose([transforms.CenterCrop(299), transforms.Resize((224, 224)),
                                          transforms.ToTensor(), norm])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        return self.tf(img), torch.tensor(self.c[i]).float(), int(self.y[i])


class Synth(torch.utils.data.Dataset):
    def __init__(self, split, seed=42):
        d = np.load(f'{ROOT}/data/synth_{seed}.npz')  # regenerated per seed, as in the SCBM paper
        self.x = torch.from_numpy(d[split + '_x'])
        self.c = torch.from_numpy(d[split + '_c']).float()
        self.y = torch.from_numpy(d[split + '_y']).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.c[i], self.y[i]


class CIFAR(torch.utils.data.Dataset):
    """CIFAR-10 with CLIP-inferred concepts (SCBM / Label-free CBM concept set). Images stay uint8 [3,32,32];
    augmentation + resizing to 224 happens on the GPU in prep_batch (same transforms as SCBM's loader)."""
    def __init__(self, split, name='cifar10'):
        d = np.load(f'{ROOT}/data/{name}.npz')
        self.x = torch.from_numpy(d[split + '_x'])  # uint8 [N,3,32,32]
        self.c = torch.from_numpy(d[split + '_c']).float()
        self.y = torch.from_numpy(d[split + '_y']).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.c[i], self.y[i]


class Feat(torch.utils.data.Dataset):
    """Precomputed frozen-backbone features (src/prep_lf.py): returns (2048-d float feature, concepts, label)."""
    def __init__(self, split, name):
        d = np.load(f'{ROOT}/data/{name}.npz')
        self.x = torch.from_numpy(d[split + '_f'].astype(np.float32))
        self.c = torch.from_numpy(d[split + '_c']).float()
        self.y = torch.from_numpy(d[split + '_y']).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.c[i], self.y[i]


DATA = {'cub': dict(C=112, K=200, enc='resnet18'), 'cubi': dict(C=112, K=200, enc='resnet18'),
        'synth': dict(C=100, K=2, enc='fcnn', p=1500), 'cifar10': dict(C=143, K=10, enc='simple_cnn'),
        'cifar100': dict(C=892, K=100, enc='simple_cnn'),
        # frozen ImageNet ResNet-50 features (Label-free / post-hoc CBM setting)
        'c10lf': dict(C=143, K=10, enc='feat', p=2048), 'c100lf': dict(C=892, K=100, enc='feat', p=2048),
        'cublf': dict(C=112, K=200, enc='feat', p=2048), 'cubclip': dict(C=370, K=200, enc='feat', p=2048)}
FEAT = ('c10lf', 'c100lf', 'cublf', 'cubclip')
IMG = ('cub', 'cubi', 'cifar10', 'cifar100')


def get_data(name, split, train_aug=False, seed=42):
    if name in ('cub', 'cubi'):
        return CUB(split, train_aug, fname='cub' if name == 'cub' else 'cub_inst')
    if name in ('cifar10', 'cifar100'):
        return CIFAR(split, name)
    if name in FEAT:
        return Feat(split, name)
    return Synth(split, seed)


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep_batch(name, x, train):
    """GPU preprocessing for CIFAR-10 (SCBM: ColorJitter(brightness=32/255, saturation=(.5,1.5)) -> Resize 224
    -> RandomHorizontalFlip -> Normalize). Other datasets are already preprocessed by their loaders."""
    if name not in ('cifar10', 'cifar100'):
        return x
    x = x.float() / 255.0
    B = x.size(0)
    if train:
        bf = torch.empty(B, 1, 1, 1, device=x.device).uniform_(1 - 32 / 255, 1 + 32 / 255)
        sf = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.5, 1.5)
        x = (x * bf).clamp(0, 1)
        gray = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = (sf * x + (1 - sf) * gray).clamp(0, 1)
    x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
    if train:
        flip = torch.rand(B, device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


# ----------------------------------------------------------------------------- encoders
class FCNNEncoder(nn.Module):  # identical to SCBM's synthetic encoder
    def __init__(self, num_inputs, num_hidden=256, num_deep=2):
        super().__init__()
        self.fc0 = nn.Linear(num_inputs, num_hidden)
        self.bn0 = nn.BatchNorm1d(num_hidden)
        self.fcs = nn.ModuleList([nn.Linear(num_hidden, num_hidden) for _ in range(num_deep)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(num_hidden) for _ in range(num_deep)])
        self.dp = nn.Dropout(0.05)

    def forward(self, x):
        z = self.bn0(self.dp(F.relu(self.fc0(x))))
        for bn, fc in zip(self.bns, self.fcs):
            z = bn(self.dp(F.relu(fc(z))))
        return z


class SimpleCNN(nn.Sequential):  # SCBM's CIFAR encoder ('simple_CNN')
    def __init__(self, nf=256):
        super().__init__(nn.Conv2d(3, 32, 5, 3), nn.ReLU(), nn.Conv2d(32, 64, 5, 3), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Dropout(0.25), nn.Flatten(), nn.Linear(9216, nf), nn.ReLU())


def make_encoder(kind, p=None):
    if kind == 'simple_cnn':
        return SimpleCNN(), 256
    if kind == 'feat':  # trainable adapter on frozen features (same 256-d width as the CIFAR CNN encoder)
        return nn.Sequential(nn.Linear(p, 256), nn.ReLU()), 256
    if kind == 'resnet18':
        m = models.resnet18(weights=None)
        m.load_state_dict(torch.load(f'{ROOT}/weights/resnet18-5c106cde.pth', weights_only=False))
        m.fc = nn.Identity()
        return m, 512
    return FCNNEncoder(p), 256


# ----------------------------------------------------------------------------- model
def log_bern(logits, c):
    """log Bern(c; sigmoid(logits)), broadcasting."""
    logits, c = torch.broadcast_tensors(logits, c)
    return -F.binary_cross_entropy_with_logits(logits, c, reduction='none')


class ConceptModel(nn.Module):
    def __init__(self, data, ctype, n_mix=10, cov_type='amortized', M=100, M_mix=10, epochs=300, mixform='amort', soft=False, ydetach=False):
        super().__init__()
        self.soft = bool(soft)
        self.ydetach = bool(ydetach)  # mix: the target loss does not update the latent-class parameters (b, pi)
        info = DATA[data]
        self.C, self.ncls, self.ctype, self.cov_type = info['C'], info['K'], ctype, cov_type
        self.M, self.M_mix, self.nK = M, M_mix, n_mix
        self.enc, nf = make_encoder(info['enc'], info.get('p'))
        C = self.C
        if ctype == 'cbm':
            self.mu = nn.Linear(nf, C)
        elif ctype == 'scbm':
            self.mu = nn.Linear(nf, C)
            ntri = C * (C + 1) // 2
            if cov_type == 'global':
                self.sig = nn.Parameter(torch.zeros(ntri))
            else:
                self.sig = nn.Linear(nf, ntri)
                self.sig.weight.data *= 0.01
            r, c = torch.tril_indices(C, C)
            self.register_buffer('tri_r', r)
            self.register_buffer('tri_c', c)
        elif ctype == 'mix':
            # mixform: 'amort'  eta_k(x) = W_k h(x) + b_k          (amortised component logits)
            #          'global' eta_k    = b_k                    (latent class regression, Dayton & Macready 1988)
            #          'shift'  eta_k(x) = mu(x) + b_k            (shared x-effect + class-specific offsets)
            self.mixform = mixform
            if mixform == 'amort':
                self.mu = nn.Linear(nf, n_mix * C)
            else:
                self.b = nn.Parameter(torch.randn(n_mix, C) * (1.0 if mixform == 'global' else 0.1))
                if mixform == 'shift':
                    self.mu = nn.Linear(nf, C)
            self.pi = nn.Linear(nf, n_mix)      # mixing logits
        elif ctype in ('cem', 'lccem'):
            # Concept Embedding Model (Espinosa Zarlenga et al. 2022), as in the SCBM code: per-concept positive / negative
            # embeddings (Linear + LeakyReLU, size 16), shared scoring layer -> concept probability p_j, embedding
            # z_j = p_j c_j+ + (1 - p_j) c_j-, linear head on the concatenation; no training-time interventions.
            # lccem: the concept probabilities come from the latent-class mixture, logit p_kj = s_j(x) + b_kj (shift form)
            self.emb = 16
            self.pos = nn.Sequential(nn.Linear(nf, C * self.emb), nn.LeakyReLU())
            self.neg = nn.Sequential(nn.Linear(nf, C * self.emb), nn.LeakyReLU())
            self.score = nn.Linear(2 * self.emb, 1)
            if ctype == 'lccem':
                self.mixform = 'shift'
                self.b = nn.Parameter(torch.randn(n_mix, C) * 0.1)
                self.pi = nn.Linear(nf, n_mix)
        self.pred_dim = 1 if self.ncls == 2 else self.ncls
        self.head = nn.Linear(C * self.emb if ctype in ('cem', 'lccem') else C, self.pred_dim)
        # temperature schedule of SCBM (1 -> 0.5 over training)
        self.epochs = epochs
        self.temp_decay = (math.log(0.5) - math.log(1.0)) / float(epochs)

    def temp(self, epoch):
        return max(math.exp(self.temp_decay * epoch), 0.5)

    # --- distribution parameters
    def features(self, x):
        return self.enc(x)

    def params(self, h):
        h = h.float()
        if self.ctype == 'cbm':
            return dict(mu=self.mu(h))
        if self.ctype == 'scbm':
            mu = self.mu(h)
            s = self.sig.expand(h.size(0), -1) if self.cov_type == 'global' else self.sig(h)
            L = torch.zeros(h.size(0), self.C, self.C, device=h.device)
            L[:, self.tri_r, self.tri_c] = s
            d = torch.arange(self.C, device=h.device)
            L[:, d, d] = F.softplus(L[:, d, d]) + 1e-6
            return dict(mu=mu, L=L)
        if self.ctype == 'mix':
            if self.mixform == 'amort':
                mu = self.mu(h).view(-1, self.nK, self.C)
            elif self.mixform == 'global':
                mu = self.b.unsqueeze(0).expand(h.size(0), -1, -1)
            else:
                mu = self.mu(h).unsqueeze(1) + self.b.unsqueeze(0)
            return dict(mu=mu, logpi=F.log_softmax(self.pi(h), -1))
        if self.ctype in ('cem', 'lccem'):
            B = h.size(0)
            cp, cn = self.pos(h).view(B, self.C, self.emb), self.neg(h).view(B, self.C, self.emb)
            sc = self.score(torch.cat([cp, cn], -1)).squeeze(-1)  # [B,C] concept logits
            if self.ctype == 'cem':
                return dict(mu=sc, cp=cp, cn=cn)
            return dict(mu=sc.unsqueeze(1) + self.b.unsqueeze(0), logpi=F.log_softmax(self.pi(h), -1), cp=cp, cn=cn)

    def cem_marg(self, P):
        """concept probabilities feeding the embeddings: CEM sigmoid(score); LC-CEM mixture marginal"""
        if self.ctype == 'cem':
            return torch.sigmoid(P['mu'])
        return (P['logpi'].exp().unsqueeze(-1) * torch.sigmoid(P['mu'])).sum(1)

    def cem_ylp(self, P, p):
        """log p(y) from concept probabilities p [B,C] through the CEM embeddings"""
        z = p.unsqueeze(-1) * P['cp'] + (1 - p).unsqueeze(-1) * P['cn']
        logits = self.head(z.flatten(1))
        if self.pred_dim == 1:
            return torch.stack([F.logsigmoid(-logits[..., 0]), F.logsigmoid(logits[..., 0])], -1)
        return F.log_softmax(logits, -1)

    # --- y head on concept samples  c: [B, S, C]  -> log p(y) [B, ncls] averaged over S (optionally weighted)
    def y_logprob(self, c, logw=None):
        logits = self.head(c)  # [B,S,P]
        if self.pred_dim == 1:
            lp = torch.stack([F.logsigmoid(-logits[..., 0]), F.logsigmoid(logits[..., 0])], -1)
        else:
            lp = F.log_softmax(logits, -1)
        if logw is None:
            logw = torch.full(lp.shape[:2], -math.log(lp.size(1)), device=lp.device)
        return torch.logsumexp(lp + logw.unsqueeze(-1), 1)

    def relaxed_hard(self, probs, temp):
        rel = RelaxedBernoulli(temperature=temp, probs=probs.clamp(1e-6, 1 - 1e-6)).rsample()
        return (rel > 0.5).float() - rel.detach() + rel

    # --- training forward: returns (log p(y|x) [B,ncls], concept NLL [B], extra reg scalar, marginal probs [B,C])
    def forward_train_from_h(self, h, c, epoch):
        """c may contain -1 for missing concept labels; the concept likelihood then uses observed entries only
        (exact marginalisation of the missing ones for every model)."""
        P = self.params(h)
        m = (c >= 0).float()
        c = c.clamp(min=0)
        t = self.temp(epoch)
        reg = torch.zeros((), device=c.device)
        if self.ctype == 'cbm':
            p = torch.sigmoid(P['mu'])
            samp = self.relaxed_hard(p.unsqueeze(1).expand(-1, self.M, -1), t)
            ylp = self.y_logprob(samp)
            cnll = -(log_bern(P['mu'], c) * m).sum(-1)
            marg = p
        elif self.ctype == 'scbm':
            eps = torch.randn(c.size(0), self.M, self.C, device=c.device)
            eta = P['mu'].unsqueeze(1) + torch.einsum('bij,bmj->bmi', P['L'], eps)  # [B,M,C]
            pr = torch.sigmoid(eta)
            samp = self.relaxed_hard(pr, t)
            ylp = self.y_logprob(samp)
            ll = (log_bern(eta, c.unsqueeze(1)) * m.unsqueeze(1)).sum(-1)  # [B,M]
            cnll = -(torch.logsumexp(ll, 1) - math.log(self.M))
            marg = pr.mean(1)
        elif self.ctype == 'mix':
            mu, logpi = P['mu'], P['logpi']  # [B,K,C],[B,K]
            ll_k = (log_bern(mu, c.unsqueeze(1)) * m.unsqueeze(1)).sum(-1)  # [B,K]
            cnll = -torch.logsumexp(logpi + ll_k, -1)  # exact
            pk = torch.sigmoid(mu)
            if self.ydetach:  # y path sees b and pi as constants: the class structure is fit by the concept likelihood only
                mu_y = (self.mu(h.float()).unsqueeze(1) + self.b.detach().unsqueeze(0)) if self.mixform == 'shift' else mu
                pk, logpi = torch.sigmoid(mu_y), logpi.detach()
            B = c.size(0)
            samp = self.relaxed_hard(pk.unsqueeze(2).expand(-1, -1, self.M_mix, -1), t)  # [B,K,Mm,C]
            # exact marginalisation over the component index: weights pi_k / Mm
            logw = (logpi.unsqueeze(-1) - math.log(self.M_mix)).expand(-1, -1, self.M_mix).reshape(B, -1)
            ylp = self.y_logprob(samp.reshape(B, -1, self.C), logw)
            marg = (logpi.exp().unsqueeze(-1) * pk).sum(1)  # (with ydetach: same values, detached w.r.t. b / pi)
        if self.soft and self.ctype in ('cbm', 'scbm', 'mix'):
            ylp = self.y_logprob(marg.unsqueeze(1))  # soft bottleneck: head on marginal concept probabilities
        if self.ctype == 'cem':
            marg = torch.sigmoid(P['mu'])
            cnll = -(log_bern(P['mu'], c) * m).sum(-1)
            ylp = self.cem_ylp(P, marg)
        elif self.ctype == 'lccem':
            ll_k = (log_bern(P['mu'], c.unsqueeze(1)) * m.unsqueeze(1)).sum(-1)
            cnll = -torch.logsumexp(P['logpi'] + ll_k, -1)  # exact
            marg = self.cem_marg(P)
            ylp = self.cem_ylp(P, marg)
        return ylp, cnll, reg, marg, P

    def prec_reg(self, L):
        """SCBM's L1 penalty on off-diagonal precision entries."""
        Li = torch.linalg.solve_triangular(L, torch.eye(self.C, device=L.device).expand_as(L), upper=False)
        prec = Li.transpose(1, 2) @ Li
        off = prec.abs().sum((1, 2)) - prec.diagonal(dim1=1, dim2=2).abs().sum(-1)
        return (off / (self.C * (self.C - 1))).mean()


def ci_logits(mu_S, Sig_S, c_S, level, outer=40, inner=8):
    """SCBM's ConfIntervalOptimalStrategy, batched and solved exactly:
        argmin_theta sum_j BCE(theta_j, c_j)  s.t.  (theta-mu)^T Sig^-1 (theta-mu) <= chi2_level(n),
                                                   s_j (theta_j - mu_j) >= 0,   s = 2c-1.
    With d = s*(theta-mu) >= 0 and A = S Sig^-1 S this is  min_{d>=0} sum softplus(-(s mu + d)) s.t. d'Ad <= r^2,
    a convex problem; the constraint is active, so we bisect on the multiplier lambda (log scale) and solve
    each inner problem min_{d>=0} f(d) + lambda/2 d'Ad by projected Newton (warm-started)."""
    from scipy.stats import chi2
    B, n = mu_S.shape
    r2 = chi2.ppf(level, df=n)
    s = 2 * c_S - 1
    A = s.unsqueeze(-1) * torch.linalg.inv(Sig_S) * s.unsqueeze(-2)
    A = 0.5 * (A + A.transpose(1, 2))
    m = s * mu_S
    I = torch.eye(n, device=mu_S.device, dtype=mu_S.dtype)
    lo = torch.full((B,), -12.0, device=mu_S.device, dtype=mu_S.dtype)
    hi = torch.full((B,), 12.0, device=mu_S.device, dtype=mu_S.dtype)
    d = torch.zeros_like(mu_S)

    def obj(d, lam):
        return torch.nn.functional.softplus(-(m + d)).sum(-1) + 0.5 * lam * (d.unsqueeze(1) @ A @ d.unsqueeze(-1)).view(-1)

    for _ in range(outer):
        lam = torch.exp(0.5 * (lo + hi) * math.log(10))
        for _ in range(inner):
            sg = torch.sigmoid(-(m + d))
            g = -sg + lam.unsqueeze(-1) * (A @ d.unsqueeze(-1)).squeeze(-1)
            free = ((d > 1e-12) | (g < 0)).to(d.dtype)
            H = torch.diag_embed(sg * (1 - sg)) + lam.view(-1, 1, 1) * A
            Hm = H * free.unsqueeze(-1) * free.unsqueeze(-2) + torch.diag_embed(1 - free)
            step = torch.linalg.solve(Hm, (g * free).unsqueeze(-1)).squeeze(-1)
            f0 = obj(d, lam)
            t = torch.ones(B, 1, device=d.device, dtype=d.dtype)
            for _ in range(6):  # batched backtracking
                dn = torch.clamp(d - t * step, min=0)
                bad = (obj(dn, lam) > f0 + 1e-12).unsqueeze(-1)
                t = torch.where(bad, t * 0.5, t)
            d = torch.where(bad, d, torch.clamp(d - t * step, min=0))
        q = (d.unsqueeze(1) @ A @ d.unsqueeze(-1)).view(-1)
        big = q > r2  # constraint violated -> need larger lambda
        lo = torch.where(big, 0.5 * (lo + hi), lo)
        hi = torch.where(big, hi, 0.5 * (lo + hi))
    # final feasibility: scale back onto the ellipsoid if marginally outside
    q = (d.unsqueeze(1) @ A @ d.unsqueeze(-1)).view(-1)
    d = d * torch.clamp(torch.sqrt(r2 / q.clamp(min=1e-30)), max=1.0).unsqueeze(-1)
    return mu_S + s * d


def em_bernoulli_mixture(X, K, iters=300, restarts=5, a=1.0, seed=0):
    """MAP-EM for a latent class model (mixture of product Bernoullis) with Beta(a,a)/Dirichlet smoothing.
    X: [N,C] binary tensor (on GPU), -1 = missing (ignored in the likelihood).
    Returns (log weights [K], component probs [K,C], best loglik per sample)."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    Mk = (X >= 0).float(); X = X.clamp(min=0)
    N, C = X.shape
    best = None
    for r in range(restarts):
        # k-means++ init (Hamming distance D^2 sampling), softened
        idx = [int(torch.randint(N, (1,), generator=g, device=X.device))]
        dmin = ((X - X[idx[0]]).abs() * Mk * Mk[idx[0]]).sum(1)
        for _ in range(K - 1):
            j = int(torch.multinomial(dmin ** 2 + 1e-12, 1, generator=g))
            idx.append(j); dmin = torch.minimum(dmin, ((X - X[j]).abs() * Mk * Mk[j]).sum(1))
        p = torch.where(Mk[idx] > 0, X[idx] * 0.8 + 0.1, torch.full_like(X[idx], 0.5))
        w = torch.full((K,), 1.0 / K, device=X.device)
        for it in range(iters):
            ll = (X * Mk) @ torch.log(p).T + ((1 - X) * Mk) @ torch.log(1 - p).T + torch.log(w)  # [N,K]
            lse = torch.logsumexp(ll, 1, keepdim=True)
            R = torch.exp(ll - lse)
            nk = R.sum(0)
            w = (nk + a - 1 + 1e-3) / (N + K * (a - 1) + K * 1e-3)
            p = ((R.T @ (X * Mk)) + a) / ((R.T @ Mk) + 2 * a)
        L = lse.mean().item()
        if best is None or L > best[2]:
            best = (torch.log(w), p, L)
    return best


class Thermal:
    """GPU temperature guard: every `period` s read the temperature of this job's GPU (env GPU_ID, nvidia-smi index);
    if it is >= hot, pause until it cools to <= cool or `max_pause` s have passed (shared servers can idle
    near the threshold, so waiting for a low absolute temperature can stall a job). Keeps the peak near `hot`."""
    def __init__(self, hot=82, cool=77, period=15, max_pause=120):
        import subprocess, time
        self.sp, self.time = subprocess, time
        self.gpu = os.environ.get('GPU_ID')
        hot, cool = int(os.environ.get('THERMAL_HOT', hot)), int(os.environ.get('THERMAL_COOL', cool))  # per-GPU override
        period = float(os.environ.get('THERMAL_PERIOD', period))
        self.hot, self.cool, self.period, self.max_pause, self.last, self.paused = hot, cool, period, max_pause, 0.0, 0.0

    def temp(self):
        try:
            return int(self.sp.check_output(['nvidia-smi', '-i', self.gpu, '--query-gpu=temperature.gpu',
                                             '--format=csv,noheader'], timeout=10).decode().strip())
        except Exception:
            return 0

    def tick(self):
        if self.gpu is None or self.time.time() - self.last < self.period:
            return
        self.last = self.time.time()
        if self.temp() >= self.hot:
            t0 = self.time.time()
            torch.cuda.synchronize()
            while self.temp() > self.cool and self.time.time() - t0 < self.max_pause:
                self.time.sleep(5)
            self.paused += self.time.time() - t0
