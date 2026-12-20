# LC-CBM: Latent-Class Concept Bottleneck Models

Code for **Latent-Class Concept Bottleneck Models: Exact Interventions through Discrete Concept Dependencies**.

Concept bottleneck models (CBMs) predict human-interpretable concepts and then the target from the concepts, so a
user can *intervene* by correcting concepts at test time. To propagate a correction to the other concepts, the model
needs a joint distribution over concepts. LC-CBM models it as a **finite mixture of product-Bernoulli distributions**
(latent classes):

```
p(c | x) = sum_k pi_k(x) prod_j Bern(c_j ; sigmoid(mu_j(x) + b_kj))
```

- The class profiles `b` are initialized by EM.
- After observing concepts `c_S`, the posterior over classes, and therefore over all remaining concepts, is updated
  by **exact Bayes' rule**. No Monte-Carlo sampling is needed, unlike the logit-normal Stochastic CBM (SCBM).
- The same code implements the baselines: hard / soft CBM (Koh et al., 2020), global / amortized SCBM
  (Vandenhirtz et al., 2024), CEM and LC-CEM. Choose the model with `--ctype`.

## Results

Test set, mean ± sd over seeds. Brier and ECE are per-concept calibration metrics (lower is better).
All models use the same encoder, data and training protocol, and hyper-parameters are selected on the validation split.

| Dataset | Method | Concept acc. ↑ | Target acc. ↑ | Concept Brier ↓ | Concept ECE ↓ | Seeds |
|---|---|---|---|---|---|---|
| Synthetic | Hard CBM | 61.45 ± 1.97 | 58.78 ± 5.63 | 28.76 ± 1.35 | 22.33 ± 1.29 | 10 |
| | Global SCBM | 62.03 ± 1.53 | 58.08 ± 6.90 | 27.34 ± 1.04 | 19.67 ± 1.01 | 5 |
| | Amortized SCBM | 62.41 ± 2.08 | 59.12 ± 5.82 | 25.55 ± 1.33 | 15.49 ± 1.61 | 10 |
| | **LC-CBM** | **62.67 ± 1.92** | **59.23 ± 5.96** | **24.15 ± 0.95** | **11.78 ± 0.85** | 10 |
| CUB | Hard CBM | 95.15 ± 0.09 | 67.26 ± 0.78 | 3.80 ± 0.07 | 2.42 ± 0.09 | 10 |
| | Global SCBM | 95.15 ± 0.06 | 67.72 ± 0.27 | 3.75 ± 0.04 | 2.31 ± 0.05 | 5 |
| | Amortized SCBM | 95.44 ± 0.10 | 69.85 ± 0.69 | 3.49 ± 0.08 | 1.79 ± 0.10 | 10 |
| | **LC-CBM** | **96.07 ± 0.05** | **72.35 ± 0.40** | **3.01 ± 0.03** | **1.09 ± 0.04** | 10 |
| CIFAR-10 | Hard CBM | 85.41 ± 0.06 | 68.82 ± 0.34 | 10.52 ± 0.06 | 5.17 ± 0.19 | 10 |
| | Global SCBM | 85.80 ± 0.05 | 70.07 ± 0.65 | 10.01 ± 0.05 | 3.00 ± 0.15 | 5 |
| | Amortized SCBM | 85.92 ± 0.04 | 70.89 ± 0.30 | 9.91 ± 0.02 | 2.35 ± 0.11 | 10 |
| | **LC-CBM** | **86.47 ± 0.02** | **71.47 ± 0.29** | **9.49 ± 0.02** | **0.97 ± 0.07** | 10 |
| CIFAR-100 | Hard CBM | 84.39 ± 0.03 | 38.02 ± 0.48 | 11.09 ± 0.01 | 4.16 ± 0.06 | 3 |
| | Global SCBM | 84.76 ± 0.04 | 39.84 ± 0.14 | 10.68 ± 0.03 | 2.48 ± 0.05 | 3 |
| | Amortized SCBM | **84.85 ± 0.04** | 38.19 ± 0.58 | **10.61 ± 0.03** | **1.67 ± 0.17** | 3 |
| | **LC-CBM** | 84.59 ± 0.05 | **39.90 ± 0.85** | 10.85 ± 0.04 | 3.39 ± 0.07 | 3 |

## Repository layout

```
src/cbm.py            models (ConceptModel, --ctype cbm | scbm | mix | cem | lccem) and datasets
src/train.py          training, resumable from results/ckpt/<tag>.state.pt -> results/<tag>.json (val/test metrics)
src/intervene.py      intervention curves (uncertainty / random policies, optional noisy interventions)
                      -> results/interv/<tag>.json
src/eval_calib.py     per-concept Brier / ECE (SCBM Table-3 protocol) -> results/calib/<tag>.json
src/prep_*.py         dataset builders -> data/*.npz
configs/selected_<ds>.json   LC-CBM hyper-parameters selected on validation (selected_cem_* = LC-CEM)
raw/*_filtered.txt    Label-free-CBM concept lists (CIFAR-10: 143, CIFAR-100: 892, CUB-CLIP: 370); raw/attributes.txt (CUB)
run.sh                train -> interventions -> calibration for one run
download.sh           raw datasets and ImageNet-pretrained ResNet weights
```

All paths are relative to the repository root (`raw/`, `data/`, `weights/`, `results/`, `logs/`).
Datasets, weights, checkpoints and results are not included. Build them with the steps below.

## Setup (once)
```bash
pip install -r requirements.txt          # torch with CUDA
./download.sh                            # CIFAR-10/100, CUB_200_2011, ResNet-18/50 ImageNet weights
mkdir -p data
python src/prep_synth.py 42 73 666 777 1009      # synthetic (one file per seed)
python src/prep_cub.py                           # CUB (112 class-level attributes, Koh et al.)
python src/prep_cifar.py cifar10                 # CIFAR-10 + CLIP ViT-B/32 concept labels (GPU)
python src/prep_cifar.py cifar100                # CIFAR-100 (892 concepts)
python src/prep_lf.py                            # frozen ResNet-50 feature datasets c10lf c100lf cublf cubclip (needs the above)
```

## Running
```bash
GPU=0 INTERV_ARGS='--policies unc,random' ./run.sh <tag> <train args> --seed <s>
```
- The tag convention is `f<dataset>_<model>_s<seed>`, for example `fcifar100_lc_s42`.
- `GPU_MEM_GB` (default 11) caps the GPU memory per process. Two runs fit on one 24 GB GPU.
- Runs resume after a crash: re-run the same command.

LC-CBM arguments are every key of `configs/selected_<ds>.json["args"]`, written as `--key value`:
```bash
ARGS=$(python -c "import json;a=json.load(open('configs/selected_cifar100.json'))['args'];print(' '.join(f'--{k} {v}' for k,v in a.items()))")
GPU=0 INTERV_ARGS='--policies unc,random --max_n 100' ./run.sh fcifar100_lc_s42 $ARGS --seed 42
```

| model | train args | INTERV_ARGS (add `--max_n 100` for cifar100, c100lf, cubclip) |
|---|---|---|
| LC-CBM | `$(selected_<ds>.json args)` | `--policies unc,random` |
| Hard CBM | `--data <ds> --ctype cbm` | `--policies unc,random` |
| Soft CBM | `--data <ds> --ctype cbm --soft 1` (soft LC-CBM: LC args + `--soft 1`) | `--policies unc,random` |
| Amortized SCBM | `--data <ds> --ctype scbm` | `--policies unc,random --strategies scbm_ci` |
| Global SCBM | `--data <ds> --ctype scbm --cov global` | `--policies unc,random --strategies scbm_ci` |
| CEM | `--data <ds> --ctype cem` | `--policies unc,random` |
| LC-CEM | `$(selected_cem_<ds>.json args)` | `--policies unc,random` |

Dataset-specific settings:
- Datasets: `synth, cub, cifar10, cifar100`, plus the frozen-R50 ones `c10lf, c100lf, cublf, cubclip`.
- For cifar100 and c100lf, the baselines also take `--M 10`.
- Seeds: 42 73 666 777 1009 (cifar100 / c100lf: 42 73 666 only).
- Run time on one 24 GB GPU:
  - cifar100: about 10-12 h per run.
  - cub and cifar10: a few hours.
  - synth and the *lf datasets: minutes to about 1 h.

## Outputs / metrics
- `results/<tag>.json`: `test.{c_acc, y_acc, c_nll, c_brier, ece}`.
- `results/calib/<tag>.json`: `c_brier`, `c_ece`. These are the per-concept numbers reported in the paper.
- `results/interv/<tag>.json`: `curves['unc/<strategy>']['y_acc']`, the target accuracy after revealing n = 0..max_n concepts.
  - The paper's "AUC (unc.)" is the mean of this list.
  - The strategy is `mix` for LC-CBM, `scbm_ci` for SCBM, `cem` for CEM, `lccem` for LC-CEM, and `cbm` for CBM.
- Report the mean ± sd over seeds on the test split. Select models on validation only.

### Noisy interventions

`intervene.py --noise e` flips every revealed concept with probability `e` (the same flips for all models).
`--noise_aware 1` treats the revealed values as noisy evidence `p(c~ | c)` in each model's update
(exact for LC-CBM and CBM, importance sampling for SCBM).

### Resource limits

- `GPU_MEM_GB` (default 11) caps the GPU memory of each process.
- If `GPU_ID` (the nvidia-smi index) is set, training and interventions pause while that GPU is hotter than
  `THERMAL_HOT` (default 82 °C).

## Citation

Citation information will be added when the paper is available.
