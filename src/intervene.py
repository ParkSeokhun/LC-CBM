"""Intervention evaluation on the test set.

For every number n of intervened concepts we report target accuracy / NLL and concept accuracy.
Policies: 'random' (a fixed random concept order per test point, identical for all models) and
'unc' (intervene on the concept whose current marginal probability is closest to 0.5).
Strategies:
  cbm      : set intervened concepts to the truth (no propagation)
  mix      : exact Bayesian update of the mixture weights  pi_k <- pi_k prod_{j in S} p(c_j | k)
  scbm_ci  : SCBM confidence-region strategy (batched re-implementation of ConfIntervalOptimalStrategy)
             + conditional normal for the remaining logits
  scbm_is  : exact Bayesian conditioning p(eta | c_S) for the SCBM model by self-normalised importance sampling
"""
import argparse, json, math, os, time
import numpy as np
import torch
from scipy.stats import chi2
from cbm import ConceptModel, get_data, log_bern, ci_logits, prep_batch, IMG, ROOT, Thermal
thermal = Thermal()

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True)
p.add_argument('--policies', default='unc,random')
p.add_argument('--strategies', default=None)
p.add_argument('--M', type=int, default=100)
p.add_argument('--n_is', type=int, default=4000)
p.add_argument('--level', type=float, default=0.99)
p.add_argument('--split', default='test')
p.add_argument('--max_n', type=int, default=None)
p.add_argument('--gpu_mem_gb', type=float, default=float(os.environ.get('GPU_MEM_GB', 11)))
p.add_argument('--out', default=None)
p.add_argument('--ci_dtype', default='float64')
p.add_argument('--pathwise', type=int, default=0)  # Matheron conditional sampling (always on for C > 200)  # precision of the SCBM confidence-region intervention
p.add_argument('--noise', type=float, default=0.0)      # simulated user error rate: each revealed value is flipped w.p. noise
p.add_argument('--noise_aware', type=int, default=0)    # LC-CBM: treat revealed values as noisy evidence p(c~|c) in the Bayes update
p.add_argument('--temp', default=None)  # fixed 't1,t2' temperatures (e.g. from posthoc_temp.py), applied to every batch
p.add_argument('--calib', type=int, default=0)  # temper the concept distribution to maximise val joint log-lik
a = p.parse_args()
dev = 'cuda'
torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory))
torch.set_num_threads(4)
cfg = json.load(open(f'{ROOT}/results/{a.tag}.json'))['args']
model = ConceptModel(cfg['data'], cfg['ctype'], n_mix=cfg['K'], cov_type=cfg['cov'], M_mix=cfg['M_mix'],
                     epochs=cfg['epochs'], mixform=cfg.get('mixform', 'amort'), soft=cfg.get('soft', 0)).to(dev)
model.load_state_dict(torch.load(f'{ROOT}/results/ckpt/{a.tag}.pt'))
if cfg['data'] in IMG:
    model = model.to(memory_format=torch.channels_last)
model.eval()
torch.manual_seed(0)
CIDT = getattr(torch, a.ci_dtype)

# ---------------------------------------------------------------- precompute test-set parameters
def compute_params(split, lazy=False):
    ds = get_data(cfg['data'], split, seed=cfg['seed'])
    dl = torch.utils.data.DataLoader(ds, 128, num_workers=4 if cfg['data'] in ('cub', 'cubi') else 0)
    Ps, Cs, Ys = [], [], []
    with torch.no_grad():
        for x, c, y in dl:
            x = prep_batch(cfg['data'], x.to(dev), False)
            with torch.autocast('cuda', torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16, enabled=cfg['data'] in IMG):
                h = model.features(x)
            Ps.append(h.float() if lazy else model.params(h)); Cs.append(c.to(dev)); Ys.append(y.to(dev))
    if lazy:
        return LazyP(torch.cat(Ps)), torch.cat(Cs), torch.cat(Ys)
    return {k: torch.cat([q[k] for q in Ps]) for k in Ps[0]}, torch.cat(Cs), torch.cat(Ys)


class LazyP:
    """Distribution parameters computed per batch from stored encoder features (memory: for C=892 the SCBM
    covariances of a whole test set would need tens of GB). P['mu'][idx] etc. behave like indexing a full tensor;
    idx is always a contiguous batch, the last batch is cached."""
    def __init__(self, H):
        self.H, self.key, self.val = H, None, None

    def batch(self, idx):
        key = (int(idx[0]), len(idx))
        if key != self.key:
            with torch.no_grad():
                q = model.params(self.H[idx])
                if a.temp:
                    q = temper(q, *map(float, a.temp.split(',')))
                if cfg['ctype'] == 'scbm':
                    q['L'] = q['L'].to(CIDT); q['mu'] = q['mu'].to(CIDT)
                    if q['L'].size(-1) <= 200:  # large C: only the rows Sigma[S, :] are formed (strat_scbm_ci_big)
                        q['Sigma'] = q['L'] @ q['L'].transpose(1, 2)
            self.key, self.val = key, q
        return self.val

    def __getitem__(self, k):
        return _Col(self, k)


class _Col:
    def __init__(self, p, k):
        self.p, self.k = p, k

    def __getitem__(self, idx):
        return self.p.batch(idx)[self.k]


def temper(P, t1, t2):
    """cbm: mu/t1 ; mix: logpi/t1 (renormalised), mu/t2 ; scbm: mu/t1, L*t2"""
    Q = dict(P)
    if cfg['ctype'] == 'cbm':
        Q['mu'] = P['mu'] / t1
    elif cfg['ctype'] == 'mix':
        Q['logpi'] = torch.log_softmax(P['logpi'] / t1, -1); Q['mu'] = P['mu'] / t2
    else:
        Q['mu'] = P['mu'] / t1; Q['L'] = P['L'] * t2
    return Q


def joint_nll(P, c, eps=None):
    if cfg['ctype'] == 'cbm':
        return -log_bern(P['mu'], c).sum(-1).mean().item()
    if cfg['ctype'] == 'mix':
        return -torch.logsumexp(P['logpi'] + log_bern(P['mu'], c.unsqueeze(1)).sum(-1), -1).mean().item()
    tot = 0
    for i in range(0, len(c), 256):
        eta = P['mu'][i:i + 256].unsqueeze(1) + torch.einsum('bij,bmj->bmi', P['L'][i:i + 256], eps[:len(c[i:i + 256])])
        ll = log_bern(eta, c[i:i + 256].unsqueeze(1)).sum(-1)
        tot += -(torch.logsumexp(ll, 1) - math.log(eps.size(1))).sum().item()
    return tot / len(c)


P, Ct, Yt = compute_params(a.split, lazy=not a.calib)
calib = None
if a.calib:
    Pv, Cv, _ = compute_params('val')
    eps = torch.randn(256, 500, Cv.size(1), device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    grid = torch.exp(torch.linspace(math.log(0.25), math.log(8), 21)).tolist()
    best = (joint_nll(Pv, Cv, eps), 1.0, 1.0)
    base_nll = best[0]
    with torch.no_grad():
        for t1 in grid:
            for t2 in (grid if cfg['ctype'] != 'cbm' else [1.0]):
                v = joint_nll(temper(Pv, t1, t2), Cv, eps)
                if v < best[0]:
                    best = (v, t1, t2)
    calib = dict(val_nll_before=base_nll, val_nll_after=best[0], t1=best[1], t2=best[2])
    print('calibration', calib, flush=True)
    P = temper(P, best[1], best[2])
N, C = Ct.shape
if a.noise > 0:  # the same flips for every model (fixed generator); concept accuracy is still measured against the truth
    _flip = (torch.rand(N, C, generator=torch.Generator().manual_seed(321)) < a.noise).to(dev)
    Cobs = torch.where(_flip, 1 - Ct, Ct)
else:
    Cobs = Ct
max_n = a.max_n or C
if cfg['ctype'] == 'scbm' and a.calib:
    P['L'] = P['L'].double()
    P['Sigma'] = P['L'] @ P['L'].transpose(1, 2)
    P['mu'] = P['mu'].double()
g = torch.Generator(device='cpu').manual_seed(123)
rand_order = torch.stack([torch.randperm(C, generator=g) for _ in range(N)]).to(dev)  # shared across models
BS = 512 if C <= 200 else 64
if cfg['ctype'] == 'scbm':  # the confidence-region solver is launch-bound: use the largest batch with ~0.4 GB per CxC tensor
    BS = max(64, min(N, int(1.5e8 / (8 * C * C)))) if C <= 200 else 400  # sized to fit the per-job GPU memory cap  # large C: no CxC covariance is formed


# ---------------------------------------------------------------- strategies (per batch idx, mask [b,C])
def noisy_post(pr, c):
    """p(c=1 | p(c=1)=pr, revealed noisy value c~), flip rate a.noise"""
    l1 = torch.where(c > 0.5, 1 - a.noise, a.noise)  # p(c~ | c=1); p(c~ | c=0) = 1 - l1
    return pr * l1 / (pr * l1 + (1 - pr) * (1 - l1))


def strat_cbm(idx, mask):
    pr = torch.sigmoid(P['mu'][idx])
    c = Cobs[idx]
    if a.noise_aware and a.noise > 0:  # independent concepts: only the revealed concept itself is updated
        marg = torch.where(mask, noisy_post(pr, c), pr)
        return torch.bernoulli(marg.unsqueeze(1).expand(-1, a.M, -1)), marg
    marg = torch.where(mask, c, pr)
    return torch.bernoulli(marg.unsqueeze(1).expand(-1, a.M, -1)), marg


def strat_mix(idx, mask):
    mu, logpi, c = P['mu'][idx], P['logpi'][idx], Cobs[idx]
    pk = torch.sigmoid(mu)
    if a.noise_aware and a.noise > 0:
        # revealed value c~ is noisy evidence: p(c~ | k) = (1-e) p(c=c~ | k) + e p(c!=c~ | k)
        po = torch.where(c.unsqueeze(1) > 0.5, pk, 1 - pk)
        ll = (torch.log((1 - a.noise) * po + a.noise * (1 - po)) * mask.unsqueeze(1)).sum(-1)
        post = torch.softmax(logpi + ll, -1)
        l1 = torch.where(c > 0.5, 1 - a.noise, a.noise).unsqueeze(1)          # p(c~ | c=1)
        r = pk * l1 / (pk * l1 + (1 - pk) * (1 - l1))                           # p(c=1 | k, c~) for revealed concepts
        pk = torch.where(mask.unsqueeze(1), r, pk)
        marg = (post.unsqueeze(-1) * pk).sum(1)
        k = torch.multinomial(post, a.M, replacement=True)
        return torch.bernoulli(pk.gather(1, k.unsqueeze(-1).expand(-1, -1, C))), marg
    ll = (log_bern(mu, c.unsqueeze(1)) * mask.unsqueeze(1)).sum(-1)  # [b,K]
    post = torch.softmax(logpi + ll, -1)
    marg = torch.where(mask, c, (post.unsqueeze(-1) * pk).sum(1))
    k = torch.multinomial(post, a.M, replacement=True)
    samp = torch.bernoulli(pk.gather(1, k.unsqueeze(-1).expand(-1, -1, C)))
    samp = torch.where(mask.unsqueeze(1), c.unsqueeze(1), samp)
    return samp, marg


def strat_cem(idx, mask):
    """CEM: revealed concepts' probabilities set to 0/1 (SCBM code 'hard' strategy); LC-CEM: exact posterior over
    latent classes for the remaining concept probabilities. Returns the target log-probabilities directly."""
    Pb = {k: P[k][idx] for k in (('mu', 'cp', 'cn') if cfg['ctype'] == 'cem' else ('mu', 'logpi', 'cp', 'cn'))}
    c = Cobs[idx]
    if cfg['ctype'] == 'cem':
        pr = torch.sigmoid(Pb['mu'])
    else:
        ll = (log_bern(Pb['mu'], c.unsqueeze(1)) * mask.unsqueeze(1)).sum(-1)
        post = torch.softmax(Pb['logpi'] + ll, -1)
        pr = (post.unsqueeze(-1) * torch.sigmoid(Pb['mu'])).sum(1)
    marg = torch.where(mask, c, pr)
    return 'ylp', model.cem_ylp(Pb, marg), marg


def perm_first(mask):
    return torch.argsort(mask.to(torch.int8), dim=1, descending=True, stable=True)


def strat_scbm_ci_big(idx, mask):
    """Same strategy as strat_scbm_ci for large C (CIFAR-100): never forms the CxC covariance. With S the intervened set,
    Sigma[S, :] = L[S, :] L^T, theta_S from the confidence-region problem, and the remaining logits by Matheron's rule
    eta = eta0 + (theta_S - eta0_S) Sigma_SS^-1 Sigma[S, :],  eta0 ~ N(mu, Sigma)  (exact conditional sample)."""
    mu, L, c = P['mu'][idx], P['L'][idx], Cobs[idx]
    n = int(mask[0].sum())
    b = mu.size(0)
    e0 = mu.unsqueeze(1) + torch.einsum('bij,bmj->bmi', L, torch.randn(b, a.M, C, device=dev, dtype=mu.dtype))
    if n == 0:
        eta = e0
    else:
        S = perm_first(mask)[:, :n]                                   # [b,n] intervened indices
        LS = L.gather(1, S.unsqueeze(-1).expand(-1, -1, C))           # [b,n,C]
        SigS = LS @ L.transpose(1, 2)                                 # Sigma[S, :]  [b,n,C]
        SigSS = SigS.gather(2, S.unsqueeze(1).expand(-1, n, -1))      # [b,n,n]
        thS = ci_logits(mu.gather(1, S), SigSS, c.gather(1, S).to(CIDT), a.level)
        W = torch.linalg.solve(SigSS, SigS)                           # Sigma_SS^-1 Sigma[S, :]  [b,n,C]
        eS = e0.gather(2, S.unsqueeze(1).expand(-1, a.M, -1))         # [b,M,n]
        eta = e0 + torch.einsum('bms,bsc->bmc', thS.unsqueeze(1) - eS, W)
    pr = torch.sigmoid(eta.float())
    samp = torch.where(mask.unsqueeze(1), c.unsqueeze(1), torch.bernoulli(pr))
    marg = torch.where(mask, c, pr.mean(1))
    return samp, marg


def strat_scbm_ci(idx, mask):
    if C > 200:
        return strat_scbm_ci_big(idx, mask)
    mu, Sig, c = P['mu'][idx], P['Sigma'][idx], Cobs[idx]
    n = int(mask[0].sum())
    b = mu.size(0)
    if n == 0:
        eta = mu.unsqueeze(1) + torch.einsum('bij,bmj->bmi', P['L'][idx], torch.randn(b, a.M, C, device=dev, dtype=mu.dtype))
    else:
        ind = perm_first(mask)
        pm = mu.gather(1, ind)
        pS = Sig.gather(1, ind.unsqueeze(2).expand(-1, -1, C)).gather(2, ind.unsqueeze(1).expand(-1, C, -1))
        pc = c.gather(1, ind).to(CIDT)
        thS = ci_logits(pm[:, :n], pS[:, :n, :n], pc[:, :n], a.level)
        if n < C:
            A = torch.linalg.solve(pS[:, :n, :n], pS[:, :n, n:]).transpose(1, 2)  # Sig_RS Sig_SS^-1
            if a.pathwise or C > 200:
                # Matheron's rule (pathwise conditioning): draw eta ~ N(mu, Sigma) jointly and correct the rest,
                # eta_R + Sig_RS Sig_SS^-1 (theta_S - eta_S) ~ N(cond. mean, cond. cov) exactly; avoids the (C-n)^2
                # conditional covariance + Cholesky, which dominates for large C (CIFAR-100: C = 892).
                e0 = mu.unsqueeze(1) + torch.einsum('bij,bmj->bmi', P['L'][idx], torch.randn(b, a.M, C, device=dev, dtype=mu.dtype))
                e0 = e0.gather(2, ind.unsqueeze(1).expand(-1, a.M, -1))
                etaR = e0[:, :, n:] + torch.einsum('brs,bms->bmr', A, thS.unsqueeze(1) - e0[:, :, :n])
            else:
                cmu = pm[:, n:] + (A @ (thS - pm[:, :n]).unsqueeze(-1)).squeeze(-1)
                ccov = pS[:, n:, n:] - A @ pS[:, :n, n:]
                ccov = 0.5 * (ccov + ccov.transpose(1, 2)) + 1e-6 * torch.eye(C - n, device=dev, dtype=ccov.dtype)
                Lr = torch.linalg.cholesky(ccov)
                etaR = cmu.unsqueeze(1) + torch.einsum('bij,bmj->bmi', Lr, torch.randn(b, a.M, C - n, device=dev, dtype=mu.dtype))
            peta = torch.cat([thS.unsqueeze(1).expand(-1, a.M, -1), etaR], -1)
        else:
            peta = thS.unsqueeze(1).expand(-1, a.M, -1)
        eta = peta.gather(2, torch.argsort(ind, 1).unsqueeze(1).expand(-1, a.M, -1))
    pr = torch.sigmoid(eta.float())
    samp = torch.where(mask.unsqueeze(1), c.unsqueeze(1), torch.bernoulli(pr))
    marg = torch.where(mask, c, pr.mean(1))
    return samp, marg


IS_CACHE = {}


def strat_scbm_is(idx, mask):
    key = (int(idx[0]), len(idx))
    if key not in IS_CACHE:  # fixed prior draws per test point (common random numbers across n)
        gg = torch.Generator(device=dev).manual_seed(key[0])
        e = torch.randn(len(idx), a.n_is, C, device=dev, generator=gg)
        IS_CACHE.clear()
        IS_CACHE[key] = (P['mu'][idx].float().unsqueeze(1) + torch.einsum('bij,bmj->bmi', P['L'][idx].float(), e))
    eta = IS_CACHE[key]
    c = Cobs[idx]
    pr = torch.sigmoid(eta)
    if a.noise_aware and a.noise > 0:  # noisy evidence: p(c~ | eta) = (1-e) p(c=c~ | eta) + e p(c!=c~ | eta); posterior of eta by IS
        po = torch.where(c.unsqueeze(1) > 0.5, pr, 1 - pr)
        lw = (torch.log((1 - a.noise) * po + a.noise * (1 - po)) * mask.unsqueeze(1)).sum(-1)
        w = torch.softmax(lw, -1)
        pr = torch.where(mask.unsqueeze(1), noisy_post(pr, c.unsqueeze(1)), pr)
        marg = (w.unsqueeze(-1) * pr).sum(1)
        k = torch.multinomial(w, a.M, replacement=True)
        return torch.bernoulli(pr.gather(1, k.unsqueeze(-1).expand(-1, -1, C))), marg, 1.0 / (w ** 2).sum(-1)
    lw = (log_bern(eta, c.unsqueeze(1)) * mask.unsqueeze(1)).sum(-1)  # [b,n_is]
    w = torch.softmax(lw, -1)
    marg = torch.where(mask, c, (w.unsqueeze(-1) * pr).sum(1))
    k = torch.multinomial(w, a.M, replacement=True)
    samp = torch.bernoulli(pr.gather(1, k.unsqueeze(-1).expand(-1, -1, C)))
    samp = torch.where(mask.unsqueeze(1), c.unsqueeze(1), samp)
    ess = 1.0 / (w ** 2).sum(-1)
    return samp, marg, ess


def head2(cs):
    l = model.head(cs)
    return torch.cat([torch.zeros_like(l), l], -1) if model.pred_dim == 1 else l


W2 = model.head.weight.detach()
W2 = torch.cat([torch.zeros_like(W2), W2], 0) if model.pred_dim == 1 else W2  # [Y, C]


def particles(st, idx, mask):
    """posterior over concepts given intervened set as weighted product-Bernoulli particles: Q [b,R,C], w [b,R]."""
    c = Cobs[idx]
    if st == 'cbm':
        return torch.sigmoid(P['mu'][idx]).unsqueeze(1), torch.ones(len(idx), 1, device=dev)
    if st == 'mix':
        mu = P['mu'][idx]
        ll = (log_bern(mu, c.unsqueeze(1)) * mask.unsqueeze(1)).sum(-1)
        return torch.sigmoid(mu), torch.softmax(P['logpi'][idx] + ll, -1)
    if st == 'scbm_is':
        strat_scbm_is(idx, mask)  # fills cache
        eta = IS_CACHE[(int(idx[0]), len(idx))]
        lw = (log_bern(eta, c.unsqueeze(1)) * mask.unsqueeze(1)).sum(-1)
        k = torch.multinomial(torch.softmax(lw, -1), 64, replacement=True)
        Q = torch.sigmoid(eta.gather(1, k.unsqueeze(-1).expand(-1, -1, C)))
        return Q, torch.full(k.shape, 1.0 / 64, device=dev)
    raise ValueError(st)


def eig_choice(st, idx, mask, budget=200, chunk=8):
    """Greedy Bayesian experimental design: pick the concept j minimising the expected posterior entropy of y,
    E_{c_j ~ p(c_j|x,c_S)} H[p(y|x,c_S,c_j)], computed from the particle representation of p(c|x,c_S)."""
    Q, w = particles(st, idx, mask)
    R = Q.size(1); Mk = max(2, budget // R)
    c = Cobs[idx]
    out = []
    for i in range(0, len(idx), chunk):
        q, ww, cc, mm = Q[i:i + chunk], w[i:i + chunk], c[i:i + chunk], mask[i:i + chunk]
        b = q.size(0)
        samp = torch.bernoulli(q.unsqueeze(2).expand(-1, -1, Mk, -1))
        samp = torch.where(mm[:, None, None, :], cc[:, None, None, :], samp)  # [b,R,Mk,C]
        lg = head2(samp)  # [b,R,Mk,Y]
        EH = 0
        for v in (0.0, 1.0):
            lgv = lg.unsqueeze(3) + (v - samp).unsqueeze(-1) * W2.t()  # [b,R,Mk,C,Y]
            qv = torch.softmax(lgv, -1).mean(2)  # [b,R,C,Y]
            lik = q if v == 1.0 else 1 - q  # [b,R,C]
            pv = (ww.unsqueeze(-1) * lik).sum(1)  # [b,C]
            post = ww.unsqueeze(-1) * lik / pv.unsqueeze(1).clamp(min=1e-12)  # [b,R,C]
            yv = (post.unsqueeze(-1) * qv).sum(1)  # [b,C,Y]
            H = -(yv * torch.log(yv.clamp(min=1e-12))).sum(-1)
            EH = EH + pv * H
        out.append(EH.masked_fill(mm, float('inf')).argmin(1))
    return torch.cat(out)


STRATS = {'cbm': ['cbm'], 'mix': ['mix'], 'scbm': ['scbm_ci', 'scbm_is'], 'cem': ['cem'], 'lccem': ['lccem']}[cfg['ctype']]
if a.strategies:
    STRATS = a.strategies.split(',')
FN = {'cbm': strat_cbm, 'mix': strat_mix, 'scbm_ci': strat_scbm_ci, 'scbm_is': strat_scbm_is, 'cem': strat_cem, 'lccem': strat_cem}

os.makedirs(f'{ROOT}/results/interv', exist_ok=True)
OUT = a.out or f'{ROOT}/results/interv/{a.tag}' + ('__cal' if a.calib else '') + '.json'
out = dict(tag=a.tag, cfg=cfg, curves={}, calib=calib, bs=BS)
if os.path.exists(OUT):  # resume: keep curves already computed
    out['curves'] = json.load(open(OUT))['curves']
t0 = time.time()
with torch.no_grad():
    for pol in a.policies.split(','):
        for st in STRATS:
            if pol == 'eig' and model.soft:
                continue  # eig_choice assumes a head on sampled hard concepts
            if (pol == 'eig' and st == 'scbm_ci') or f'{pol}/{st}' in out['curves']:
                continue  # no particle representation for the confidence-region heuristic
            fn = FN[st]
            mask = torch.zeros(N, C, dtype=torch.bool, device=dev)
            marg_all = None
            cur = dict(n=[], y_acc=[], y_nll=[], c_acc=[], ess=[])
            for n in range(0, max_n + 1):
                if n > 0 and pol == 'eig':
                    for i in range(0, N, BS):
                        idx = torch.arange(i, min(i + BS, N), device=dev)
                        j = eig_choice(st, idx, mask[idx])
                        mask[idx, j] = True
                elif n > 0:
                    if pol == 'random':
                        mask[torch.arange(N, device=dev), rand_order[:, n - 1]] = True
                    else:
                        unc = (marg_all - 0.5).abs().masked_fill(mask, float('inf'))
                        mask[torch.arange(N, device=dev), unc.argmin(1)] = True
                while True:  # on CUDA OOM (per-job memory cap) halve the batch and redo this step
                    accs, nlls, cacc, margs, esss = [], [], [], [], []
                    try:
                        for i in range(0, N, BS):
                            thermal.tick()
                            idx = torch.arange(i, min(i + BS, N), device=dev)
                            if st in ('scbm_ci',):
                                with torch.enable_grad():
                                    r = fn(idx, mask[idx])
                            else:
                                r = fn(idx, mask[idx])
                            if isinstance(r[0], str):  # CEM strategies return log p(y) directly
                                ylp, marg = r[1], r[2]
                            else:
                                samp, marg = r[0], r[1]
                                if len(r) > 2:
                                    esss.append(r[2])
                                # soft CBM: head on the (posterior) marginal concept probabilities, revealed = 0/1
                                ylp = model.y_logprob(marg.float().unsqueeze(1) if model.soft else samp.float())
                            y = Yt[idx]
                            accs.append((ylp.argmax(-1) == y).float()); nlls.append(-ylp.gather(1, y[:, None])[:, 0])
                            cacc.append(((marg > 0.5).float() == Ct[idx]).float().mean(1)); margs.append(marg)
                        break
                    except torch.OutOfMemoryError:
                        if BS <= 16:
                            raise
                        BS //= 2; IS_CACHE.clear(); torch.cuda.empty_cache()
                        if isinstance(P, LazyP):
                            P.key = None
                        print(f'OOM -> batch size {BS}', flush=True)
                marg_all = torch.cat(margs)
                cur['n'].append(n); cur['y_acc'].append(torch.cat(accs).mean().item())
                cur['y_nll'].append(torch.cat(nlls).mean().item()); cur['c_acc'].append(torch.cat(cacc).mean().item())
                cur['ess'].append(torch.cat(esss).median().item() if esss else None)
                if n % 10 == 0 or n <= 5:
                    print(f'{pol} {st} n={n} y_acc={cur["y_acc"][-1]:.4f} c_acc={cur["c_acc"][-1]:.4f} '
                          f'ess={cur["ess"][-1]} t={time.time()-t0:.0f}s', flush=True)
            out['curves'][f'{pol}/{st}'] = cur
            json.dump(out, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
out['done'] = True
json.dump(out, open(OUT + '.tmp', 'w')); os.replace(OUT + '.tmp', OUT)
