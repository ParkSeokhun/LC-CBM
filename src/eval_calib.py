"""Concept calibration on the test set, as in SCBM's Table 3 (utils/metrics.py: calc_concept_metrics):
per concept j, Brier = mean (c_j - p_j)^2 and binary ECE (10 equal-width bins on p_j, L1), averaged over concepts.
p_j is the marginal concept probability before interventions (SCBM: mean of sigmoid(eta) over 1000 MC draws).
usage: eval_calib.py [tag ...]   (no tags: every finished final run f*_s* without results/calib/<tag>.json)"""
import glob, json, os, sys
import torch
from cbm import ConceptModel, get_data, prep_batch, IMG, ROOT

dev = 'cuda'
torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ.get('GPU_MEM_GB', 11)) * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory))
torch.set_num_threads(4)
os.makedirs(f'{ROOT}/results/calib', exist_ok=True)
tags = sys.argv[1:] or sorted(os.path.basename(f)[:-5] for f in glob.glob(f'{ROOT}/results/f*_s*.json')
                              if not os.path.exists(f'{ROOT}/results/calib/' + os.path.basename(f)))


def ece_binary(p, y, bins=10):
    """torchmetrics BinaryCalibrationError(n_bins=10, norm='l1'): confidence = p, accuracy = y."""
    idx = torch.clamp((p * bins).ceil().long() - 1, 0, bins - 1)
    e = torch.zeros((), device=p.device)
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.float().mean() * (y[m].mean() - p[m].mean()).abs()
    return e.item()


for tag in tags:
    cfg = json.load(open(f'{ROOT}/results/{tag}.json'))['args']
    model = ConceptModel(cfg['data'], cfg['ctype'], n_mix=cfg['K'], cov_type=cfg['cov'], M_mix=cfg['M_mix'],
                         epochs=cfg['epochs'], mixform=cfg.get('mixform', 'amort')).to(dev)
    model.load_state_dict(torch.load(f'{ROOT}/results/ckpt/{tag}.pt'))
    model.eval()
    torch.manual_seed(0)
    dl = torch.utils.data.DataLoader(get_data(cfg['data'], 'test', seed=cfg['seed']), 128,
                                     num_workers=4 if cfg['data'] in ('cub', 'cubi') else 0)
    amp_dt = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    Ps, Cs = [], []
    with torch.no_grad():
        for x, c, y in dl:
            x = prep_batch(cfg['data'], x.to(dev), False)
            with torch.autocast('cuda', amp_dt, enabled=cfg['data'] in IMG):
                h = model.features(x)
            P = model.params(h)
            if cfg['ctype'] in ('cbm', 'cem'):
                p = torch.sigmoid(P['mu'])
            elif cfg['ctype'] in ('mix', 'lccem'):
                p = (P['logpi'].exp().unsqueeze(-1) * torch.sigmoid(P['mu'])).sum(1)
            else:
                p = 0
                for _ in range(10):  # 10 x 100 MC draws
                    eps = torch.randn(h.size(0), 100, model.C, device=dev)
                    p = p + torch.sigmoid(P['mu'].unsqueeze(1) + torch.einsum('bij,bmj->bmi', P['L'], eps)).mean(1) / 10
            Ps.append(p.float()); Cs.append(c.to(dev).float())
    p, c = torch.cat(Ps), torch.cat(Cs)
    brier = ((p - c) ** 2).mean(0)                       # per concept
    ece = torch.tensor([ece_binary(p[:, j], c[:, j]) for j in range(c.size(1))])
    out = dict(tag=tag, c_brier=brier.mean().item(), c_ece=ece.mean().item(), c_acc=((p > 0.5).float() == c).float().mean().item())
    json.dump(out, open(f'{ROOT}/results/calib/{tag}.json', 'w'))
    print(out, flush=True)
