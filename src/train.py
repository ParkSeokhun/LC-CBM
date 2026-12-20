"""Train a concept bottleneck model (cbm / scbm / mix = LC-CBM).

Crash-safe: the full training state is checkpointed to results/ckpt/<tag>.state.pt every --ckpt_every epochs
and the run resumes from it automatically when restarted with the same --tag.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from cbm import ConceptModel, get_data, log_bern, prep_batch, IMG, ROOT, Thermal

p = argparse.ArgumentParser()
p.add_argument('--data', default='cub')
p.add_argument('--ctype', default='cbm')
p.add_argument('--K', type=int, default=10)        # number of mixture components (mix)
p.add_argument('--cov', default='amortized')       # scbm covariance type
p.add_argument('--reg', type=float, default=None)  # scbm precision L1 weight (default 1 amortized, 0 global)
p.add_argument('--alpha', type=float, default=1.0) # concept loss weight
p.add_argument('--epochs', type=int, default=None)
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--bs', type=int, default=64)
p.add_argument('--M_mix', type=int, default=10)
p.add_argument('--M', type=int, default=100)  # MC samples (cbm/scbm training); SCBM paper used 10 on CIFAR-100
p.add_argument('--mixform', default='amort')
p.add_argument('--em_init', type=int, default=0)   # initialise mixture from EM fit of a latent class model to train concepts
p.add_argument('--lr_b', type=float, default=1e-3)  # lr of global component logits
p.add_argument('--seed', type=int, default=0)
p.add_argument('--wd', type=float, default=0.0)
p.add_argument('--drop', type=float, default=0.0)  # dropout on encoder features
p.add_argument('--independent', type=int, default=0)  # head trained on true concepts (Koh et al. independent CBM)
p.add_argument('--aux_head', type=float, default=0.0)  # weight of an extra head loss on the TRUE concepts, -log p(y | c)
p.add_argument('--early_stop', type=int, default=0)  # keep the checkpoint with the best validation criterion
p.add_argument('--es_crit', default='ynll+cnll')     # ynll+cnll | yacc
p.add_argument('--eval_every', type=int, default=10)
p.add_argument('--ckpt_every', type=int, default=10)
p.add_argument('--workers', type=int, default=4)
p.add_argument('--gpu_mem_gb', type=float, default=float(os.environ.get('GPU_MEM_GB', 11)))  # GPU memory cap per process (GB)
p.add_argument('--soft', type=int, default=0)  # soft CBM: head on concept probabilities instead of sampled hard concepts
p.add_argument('--ydetach', type=int, default=0)  # LC-CBM: no target-loss gradient into b / pi
p.add_argument('--b_anchor', type=float, default=0.0)  # LC-CBM: Gaussian prior lam*||b - b_EM||^2 / N_train on the class profiles
p.add_argument('--missing', type=float, default=0.0)  # fraction of training concept labels hidden (MCAR), marked -1
p.add_argument('--tag', required=True)
a = p.parse_args()
if a.epochs is None:
    from cbm import FEAT
    a.epochs = 150 if (a.data == 'synth' or a.data in FEAT) else 300
if a.ctype == 'lccem':
    a.mixform = 'shift'
if a.reg is None:
    a.reg = 1.0 if (a.ctype == 'scbm' and a.cov == 'amortized') else 0.0
torch.set_num_threads(4)

dev = 'cuda'
torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory))
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
CK = f'{ROOT}/results/ckpt'
os.makedirs(CK, exist_ok=True)
STATE = f'{CK}/{a.tag}.state.pt'
resume = torch.load(STATE, weights_only=False) if os.path.exists(STATE) else None
torch.manual_seed(a.seed); np.random.seed(a.seed % (2 ** 32))

tr = get_data(a.data, 'train', train_aug=True, seed=a.seed)
va = get_data(a.data, 'val', seed=a.seed)
te = get_data(a.data, 'test', seed=a.seed)
if a.missing > 0:  # hide a fixed random subset of the TRAINING concept labels (validation / test stay complete)
    hide = torch.rand(tuple(tr.c.shape), generator=torch.Generator().manual_seed(10007 + a.seed)) < a.missing
    if torch.is_tensor(tr.c):
        tr.c = tr.c.float().masked_fill(hide, -1.0)
    else:
        tr.c = np.where(hide.numpy(), -1.0, tr.c.astype(np.float32)).astype(np.float32)
cub = a.data in ('cub', 'cubi')
kw = dict(num_workers=a.workers if cub else 0, pin_memory=True, persistent_workers=cub)
g_dl = torch.Generator().manual_seed(a.seed)
dl_tr = torch.utils.data.DataLoader(tr, a.bs, shuffle=True, drop_last=False, generator=g_dl, **kw)
dl_va = torch.utils.data.DataLoader(va, 128, **kw)
dl_te = torch.utils.data.DataLoader(te, 128, **kw)

model = ConceptModel(a.data, a.ctype, n_mix=a.K, cov_type=a.cov, M=a.M, M_mix=a.M_mix, epochs=a.epochs, mixform=a.mixform, soft=a.soft, ydetach=a.ydetach).to(dev)
if a.ctype == 'scbm' and a.cov == 'global' and resume is None:
    # SCBM: initialise the global covariance with the empirical covariance of logit(0.05 + 0.9 c) on the training set
    Ctr0 = (tr.c if torch.is_tensor(tr.c) else torch.tensor(tr.c)).float()
    if (Ctr0 < 0).any():  # missing labels: fill with the observed concept frequency
        fr = (Ctr0.clamp(min=0) * (Ctr0 >= 0)).sum(0) / (Ctr0 >= 0).sum(0).clamp(min=1)
        Ctr0 = torch.where(Ctr0 >= 0, Ctr0, fr.expand_as(Ctr0))
    cov = torch.cov(torch.logit(0.05 + 0.9 * Ctr0).T).double()
    jit = 0.0
    while True:
        try:
            Lc = torch.linalg.cholesky(cov + jit * torch.eye(cov.size(0), dtype=cov.dtype)); break
        except Exception:
            jit = max(1e-6, jit * 10)
    r_, c_ = torch.tril_indices(model.C, model.C)
    v = Lc[r_, c_].float()
    dg = r_ == c_
    v[dg] = torch.log(torch.expm1(v[dg]).clamp_min(1e-6))  # softplus inverse of the diagonal
    with torch.no_grad():
        model.sig.copy_(v.to(dev))
amp = a.data in IMG
# bf16 autocast on Ampere+; fp16 + GradScaler on GPUs without native bf16 (TITAN RTX / Turing: bf16 is emulated, ~4x slower)
AMP_DT = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=amp and AMP_DT == torch.float16)
if amp:
    model = model.to(memory_format=torch.channels_last)
log = open(f'{ROOT}/logs/{a.tag}.log', 'a')
if a.ctype in ('mix', 'lccem') and a.em_init and resume is None:
    from cbm import em_bernoulli_mixture
    lw, pk, L = em_bernoulli_mixture(tr.c.float().to(dev) if torch.is_tensor(tr.c) else torch.tensor(tr.c).float().to(dev), a.K, seed=a.seed)
    print('EM init train loglik', L, file=log, flush=True)
    with torch.no_grad():
        lg = torch.logit(pk.clamp(1e-3, 1 - 1e-3))
        model.pi.bias.copy_(lw); model.pi.weight.mul_(0.1)
        if a.mixform == 'amort':
            model.mu.bias.copy_(lg.flatten()); model.mu.weight.mul_(0.1)
        else:
            model.b.copy_(lg)
            if a.mixform == 'shift' and hasattr(model, 'mu'):
                model.mu.bias.zero_(); model.mu.weight.mul_(0.1)
B0 = f'{CK}/{a.tag}.b0.pt'  # anchor of --b_anchor (EM-initialised profiles), kept for resumes
if a.b_anchor > 0:
    if resume is None or not os.path.exists(B0):
        torch.save(model.b.detach().clone(), B0)
    b0 = torch.load(B0).to(dev)
NTR = len(tr)
gb = [p_ for n_, p_ in model.named_parameters() if n_ == 'b']
hd = [p_ for n_, p_ in model.named_parameters() if n_.startswith('head.')] if a.independent else []
opt = torch.optim.Adam([{'params': [p_ for n_, p_ in model.named_parameters() if n_ != 'b' and not (a.independent and n_.startswith('head.'))]},
                        {'params': gb, 'lr': a.lr_b}, {'params': hd, 'lr': 1e-2}], lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=150, gamma=0.5)


def ece_score(prob, y, bins=10):
    conf, pred = prob.max(-1)
    acc = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1, device=prob.device)
    e = torch.zeros((), device=prob.device)
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += m.float().mean() * (acc[m].mean() - conf[m].mean()).abs()
    return e.item()


@torch.no_grad()
def evaluate(dl, M=100):
    model.eval()
    ys, yprob, cs, cp, nll = [], [], [], [], []
    for x, c, y in dl:
        x, c, y = x.to(dev, non_blocking=True), c.to(dev), y.to(dev)
        x = prep_batch(a.data, x, False)
        with torch.autocast('cuda', AMP_DT, enabled=amp):
            h = model.features(x)
        P = model.params(h)
        if a.ctype in ('cem', 'lccem'):
            marg = model.cem_marg(P)
            cn = -(log_bern(P['mu'], c).sum(-1)) if a.ctype == 'cem' else -torch.logsumexp(P['logpi'] + log_bern(P['mu'], c.unsqueeze(1)).sum(-1), -1)
            ylp = model.cem_ylp(P, marg)
        else:
            samp, marg, cn = sample_concepts(P, c, M)
            ylp = model.y_logprob(marg.float().unsqueeze(1) if a.soft else samp)
        ys.append(y); yprob.append(ylp.exp()); cs.append(c); cp.append(marg); nll.append(cn)
    ys, yprob, cs, cp, nll = map(torch.cat, (ys, yprob, cs, cp, nll))
    model.train()
    onehot = F.one_hot(ys, yprob.size(1)).float()
    return dict(y_acc=(yprob.argmax(-1) == ys).float().mean().item(), c_acc=((cp > 0.5).float() == cs).float().mean().item(),
                c_nll=nll.mean().item(), y_nll=-torch.log(yprob.gather(1, ys[:, None]).clamp(min=1e-12)).mean().item(),
                brier=((yprob - onehot) ** 2).sum(-1).mean().item(), ece=ece_score(yprob, ys),
                c_brier=((cp - cs) ** 2).mean().item())


def sample_concepts(P, c, M):
    """M joint samples of hard concepts + marginal probs + (estimated) joint concept NLL."""
    B = c.size(0)
    if a.ctype == 'cbm':
        pr = torch.sigmoid(P['mu'])
        samp = torch.bernoulli(pr.unsqueeze(1).expand(-1, M, -1))
        return samp, pr, -log_bern(P['mu'], c).sum(-1)
    if a.ctype == 'scbm':
        Mn = 1000  # many samples for the (log-mean-exp) likelihood estimate
        eps = torch.randn(B, Mn, model.C, device=c.device)
        eta = P['mu'].unsqueeze(1) + torch.einsum('bij,bmj->bmi', P['L'], eps)
        ll = log_bern(eta, c.unsqueeze(1)).sum(-1)
        nll = -(torch.logsumexp(ll, 1) - math.log(Mn))
        pr = torch.sigmoid(eta)
        return torch.bernoulli(pr[:, :M]), pr.mean(1), nll
    mu, logpi = P['mu'], P['logpi']
    pk = torch.sigmoid(mu)
    k = torch.multinomial(logpi.exp(), M, replacement=True)  # [B,M]
    samp = torch.bernoulli(pk.gather(1, k.unsqueeze(-1).expand(-1, -1, model.C)))
    nll = -torch.logsumexp(logpi + log_bern(mu, c.unsqueeze(1)).sum(-1), -1)
    return samp, (logpi.exp().unsqueeze(-1) * pk).sum(1), nll


def crit_of(ev):
    if a.es_crit == 'yacc':
        return -ev['y_acc']
    return ev['c_nll'] if a.independent else ev['y_nll'] + ev['c_nll']


start, best, t_prev = 0, (float('inf'), -1, None), 0.0
if resume is not None:
    model.load_state_dict(resume['model']); opt.load_state_dict(resume['opt']); sched.load_state_dict(resume['sched'])
    if resume.get('scaler') and scaler.is_enabled():  # empty when saved on a bf16 GPU (scaler disabled)
        scaler.load_state_dict(resume['scaler'])
    start, best, t_prev = resume['epoch'] + 1, resume['best'], resume['time']
    torch.set_rng_state(resume['rng']); torch.cuda.set_rng_state(resume['cuda_rng']); g_dl.set_state(resume['dl_rng'])
    print(f'RESUME from epoch {start}', file=log, flush=True)
else:
    print(vars(a), file=log, flush=True)
del resume
t0 = time.time() - t_prev
thermal = Thermal()
for ep in range(start, a.epochs):
    tot = np.zeros(4); n = 0
    for x, c, y in dl_tr:
        x, c, y = x.to(dev, non_blocking=True), c.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        x = prep_batch(a.data, x, True)
        if amp:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', AMP_DT, enabled=amp):
            h = model.features(x)
        if a.drop > 0:
            h = F.dropout(h.float(), a.drop, training=True)
        ylp, cnll, _, marg, P = model.forward_train_from_h(h, c, ep)
        if a.independent:
            ylp = model.y_logprob(c.unsqueeze(1))
        yl = F.nll_loss(ylp, y)
        cl = cnll.mean()
        reg = model.prec_reg(P['L']) * a.reg if a.reg > 0 else torch.zeros((), device=dev)
        loss = yl + a.alpha * cl + reg
        if a.b_anchor > 0:
            loss = loss + a.b_anchor * ((model.b - b0) ** 2).sum() / NTR
        if a.aux_head > 0:
            c_aux = torch.where(c >= 0, c, marg.detach().float())  # missing concepts: model's marginal
            ylp_aux = model.cem_ylp(P, c_aux) if a.ctype in ('cem', 'lccem') else model.y_logprob(c_aux.unsqueeze(1))
            loss = loss + a.aux_head * F.nll_loss(ylp_aux, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        thermal.tick()
        tot += np.array([loss.item(), yl.item(), cl.item(), reg.item()]) * len(y); n += len(y)
    sched.step()
    msg = f'ep {ep} loss {tot[0]/n:.4f} y {tot[1]/n:.4f} c {tot[2]/n:.4f} reg {tot[3]/n:.4f} t {time.time()-t0:.0f}s (thermal pause {thermal.paused:.0f}s)'
    if not np.isfinite(tot[0]):
        print(msg + ' NaN loss -> abort', file=log, flush=True); raise SystemExit(3)
    if (a.early_stop and (ep + 1) % a.eval_every == 0) or (ep + 1) % 10 == 0 or ep == a.epochs - 1:
        ev = evaluate(dl_va)
        msg += ' | val ' + json.dumps({k: round(v, 5) for k, v in ev.items()})
        if a.early_stop and crit_of(ev) < best[0]:
            best = (crit_of(ev), ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    print(msg, file=log, flush=True)
    if (ep + 1) % a.ckpt_every == 0 and ep < a.epochs - 1:
        tmp = STATE + '.tmp'
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep, best=best,
                        time=time.time() - t0, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                        dl_rng=g_dl.get_state()), tmp)
        os.replace(tmp, STATE)

if a.early_stop:
    model.load_state_dict(best[2])
    print('early stop: best epoch', best[1], file=log, flush=True)
if a.independent:  # fit the head to convergence on the true training concepts
    Ctr = (tr.c if torch.is_tensor(tr.c) else torch.tensor(tr.c)).float().to(dev)
    Ytr = (tr.y if torch.is_tensor(tr.y) else torch.tensor(tr.y)).long().to(dev)
    ho = torch.optim.Adam(model.head.parameters(), lr=1e-2)
    for it in range(3000):
        l_ = F.nll_loss(model.y_logprob(Ctr.unsqueeze(1)), Ytr)
        ho.zero_grad(); l_.backward(); ho.step()
    print('head refit train nll', l_.item(), file=log, flush=True)
torch.save(model.state_dict(), f'{CK}/{a.tag}.pt')
res = dict(args=vars(a), val=evaluate(dl_va), test=evaluate(dl_te), time=time.time() - t0, best_epoch=best[1])
print('FINAL', json.dumps(res), file=log, flush=True)
json.dump(res, open(f'{ROOT}/results/{a.tag}.json', 'w'))
if os.path.exists(STATE):
    os.remove(STATE)
if os.path.exists(B0):
    os.remove(B0)
log.close(); os._exit(0)
