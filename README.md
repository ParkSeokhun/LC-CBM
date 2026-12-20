<div align="center">

# LC-CBM

**Latent Class Concept Bottleneck Models**

[Seokhun Park](https://parkseokhun.github.io)

[![arXiv](https://img.shields.io/badge/arXiv-2611.36090-b31b1b.svg)](https://arxiv.org/abs/2611.36090)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.1-ee4c2c.svg)

<img src="assets/latent_class.png" width="820" alt="Local independence: concepts are dependent when the latent class is unknown and independent once it is known">

<sub>Concepts are dependent overall (seeing earrings makes a necklace more likely), but independent given the latent class.</sub>

</div>

---

Concept bottleneck models (CBMs) predict human-interpretable concepts and then the target from the concepts, so a
user can *intervene* by correcting concepts at test time. Standard CBMs treat the concepts as independent, so a
correction never propagates to the other concepts. LC-CBM explains the dependencies with a discrete **latent class**
$`z \in \{1,\dots,K\}`$: the concepts are independent within a latent class but dependent overall, i.e. the concept
distribution is an input-dependent **mixture of product-Bernoulli distributions**

$$p(c \mid x) = \sum_{k=1}^{K} \pi_k(x) \prod_{j} \mathrm{Bern}\big(c_j ;\, \sigma(\mu_j(x) + b_{kj})\big)$$

where $`\pi_k(x)`$ is a softmax over latent classes and $`b_k`$ is the concept profile of class $`k`$.
The head is linear in binary (hard) concepts, $`p(y \mid c) = \mathrm{softmax}(W_y c + w_0)`$.

- **Exact likelihood.** The concept loss is the exact negative log-likelihood (log-sum-exp over the $`K`$ classes);
  missing concept labels are simply dropped from the product.
- **Exact interventions.** After observing concepts $`c_S`$, only the class weights change, by Bayes' rule
  $`\pi_k(x, c_S) \propto \pi_k(x) L_k(x, c_S)`$, and the remaining concepts follow in closed form.
  Each revealed concept costs $`O(K)`$, with no optimization or sampling, unlike the Gaussian-logit Stochastic CBM
  (SCBM), which approximates the update with a constrained optimization.
- **Training.** Target loss (exact sum over the $`K`$ classes, $`M = 10`$ straight-through relaxed Bernoulli samples
  per class) + $`\lambda`$ · concept NLL + $`\alpha`$ · auxiliary head loss on the true concepts.
  The class profiles $`b`$ and class logits are initialized by EM on the training concept labels (App. B).
- **Plug-in.** The same latent-class layer can be added to concept embedding models (LC-CEM).
- The code also implements the baselines: Hard / Soft CBM (Koh et al., 2020), Global / Amortized SCBM
  (Vandenhirtz et al., 2024), CEM (Espinosa Zarlenga et al., 2022) and LC-CEM. Choose the model with `--ctype`.
  The Autoregressive CBM numbers in the paper are taken from Vandenhirtz et al. (2024), and ECBM (App. G) uses its
  official implementation; neither is part of this repository.

## Quick start (CPU, no download)

```bash
pip install -r requirements.txt
python examples/quickstart.py
```

The script generates a small version (6,000 samples) of the correlated-concept synthetic benchmark, trains a Hard CBM
and an LC-CBM with the same encoder and loss, and reveals concepts in random order. The CBM only overwrites the
revealed concepts, while LC-CBM also corrects the unrevealed ones through the latent-class posterior:

```text
random interventions: concept acc. / target acc. (%) after revealing n of 100 concepts
    n              Hard CBM                LC-CBM
    0        61.6 /  58.9        62.1 /  58.5
    5        63.6 /  60.6        68.3 /  64.9
   10        65.5 /  61.0        72.4 /  67.6
   20        69.2 /  63.7        77.2 /  70.2
   40        76.9 /  69.3        83.9 /  73.8
   60        84.7 /  73.8        89.4 /  75.4
  100       100.0 /  76.8       100.0 /  76.6
```

This is a short toy run for illustration, not one of the paper's experiments (those are in the next section and are
run with `run.sh` on a GPU).

## Results

Selected results from the paper (test set, %, mean ± std).
All models share the encoder of each dataset (3-layer MLP for Synthetic, ImageNet-pretrained ResNet-18 for CUB,
small CNN for CIFAR-10/100, following Vandenhirtz et al., 2024), and hyper-parameters are selected by validation
target accuracy.
Concept Brier and ECE are computed per concept and averaged (SCBM definition); Joint NLL is $`-\log p(c \mid x)`$.

**Prediction performance (paper Table 1).** $`^\ast`$ Autoregressive CBM: numbers reported by Vandenhirtz et al. (2024).

| Dataset | Method | Concept acc. ↑ | Target acc. ↑ | Concept Brier ↓ | Concept ECE ↓ | Joint NLL ↓ |
|---|---|---|---|---|---|---|
| Synthetic | Soft CBM | 61.96 ± 1.56 | 58.25 ± 6.91 | 28.40 ± 1.04 | 21.98 ± 0.96 | 97.40 ± 2.77 |
| | Hard CBM | 61.45 ± 1.97 | 58.78 ± 5.63 | 28.76 ± 1.35 | 22.33 ± 1.29 | 98.50 ± 3.78 |
| | Autoregressive CBM$`^\ast`$ | 62.17 | 59.60 | 24.84 | 13.54 | – |
| | Global SCBM | 62.03 ± 1.53 | 58.08 ± 6.90 | 27.34 ± 1.04 | 19.67 ± 1.01 | 65.87 ± 2.26 |
| | Amortized SCBM | 62.41 ± 2.08 | 59.12 ± 5.82 | 25.55 ± 1.33 | 15.49 ± 1.61 | 65.05 ± 3.10 |
| | **LC-CBM** | **62.67 ± 1.92** | **59.23 ± 5.96** | **24.15 ± 0.95** | **11.78 ± 0.85** | **52.98 ± 1.94** |
| CUB | Soft CBM | 95.20 ± 0.07 | 67.54 ± 0.45 | 3.77 ± 0.07 | 2.38 ± 0.08 | 16.46 ± 0.38 |
| | Hard CBM | 95.15 ± 0.09 | 67.26 ± 0.78 | 3.80 ± 0.07 | 2.42 ± 0.09 | 16.63 ± 0.36 |
| | Autoregressive CBM$`^\ast`$ | 95.33 | 69.24 | 3.75 | 2.73 | – |
| | Global SCBM | 95.15 ± 0.06 | 67.72 ± 0.27 | 3.75 ± 0.04 | 2.31 ± 0.05 | 12.96 ± 0.14 |
| | Amortized SCBM | 95.44 ± 0.10 | 69.85 ± 0.69 | 3.49 ± 0.08 | 1.79 ± 0.10 | 9.17 ± 0.23 |
| | **LC-CBM** | **96.07 ± 0.05** | **72.35 ± 0.40** | **3.01 ± 0.03** | **1.09 ± 0.04** | **1.21 ± 0.01** |
| CIFAR-10 | Soft CBM | 85.42 ± 0.06 | 69.60 ± 0.26 | 10.49 ± 0.06 | 5.02 ± 0.17 | 49.11 ± 0.42 |
| | Hard CBM | 85.41 ± 0.06 | 68.82 ± 0.34 | 10.52 ± 0.06 | 5.17 ± 0.19 | 49.42 ± 0.43 |
| | Autoregressive CBM$`^\ast`$ | 85.31 | 68.88 | 10.70 | 6.07 | – |
| | Global SCBM | 85.80 ± 0.05 | 70.07 ± 0.65 | 10.01 ± 0.05 | 3.00 ± 0.15 | 37.21 ± 0.34 |
| | Amortized SCBM | 85.92 ± 0.04 | 70.89 ± 0.30 | 9.91 ± 0.02 | 2.35 ± 0.11 | 37.33 ± 0.35 |
| | **LC-CBM** | **86.47 ± 0.02** | **71.47 ± 0.29** | **9.49 ± 0.02** | **0.97 ± 0.07** | **33.22 ± 0.03** |
| CIFAR-100 | Soft CBM | 84.44 ± 0.02 | 39.33 ± 0.20 | 11.06 ± 0.03 | 4.16 ± 0.25 | 316.34 ± 2.12 |
| | Hard CBM | 84.39 ± 0.03 | 38.02 ± 0.48 | 11.09 ± 0.01 | 4.16 ± 0.06 | 316.84 ± 0.16 |
| | Global SCBM | 84.76 ± 0.04 | 39.84 ± 0.14 | 10.68 ± 0.03 | 2.48 ± 0.05 | 244.69 ± 0.90 |
| | Amortized SCBM | 84.85 ± 0.04 | 38.19 ± 0.58 | 10.61 ± 0.03 | 1.67 ± 0.17 | 240.06 ± 0.06 |
| | **LC-CBM** | **85.02 ± 0.03** | **40.03 ± 0.47** | **10.49 ± 0.02** | **1.47 ± 0.09** | **224.70 ± 0.25** |

**Interventions (paper Table 2).** Normalized area under the target-accuracy curve (AUC, = average target accuracy
over all intervention steps) when concepts are revealed in order of predicted uncertainty.

| Method | Synthetic | CUB | CIFAR-10 | CIFAR-100 |
|---|---|---|---|---|
| Hard CBM | 70.75 ± 4.04 | 95.98 ± 0.09 | 81.91 ± 0.09 | 45.15 ± 0.58 |
| Global SCBM | 74.94 ± 3.22 | 97.55 ± 0.06 | 82.54 ± 0.16 | 47.58 ± 0.27 |
| Amortized SCBM | 74.82 ± 3.77 | 97.96 ± 0.15 | 82.97 ± 0.11 | 48.45 ± 0.63 |
| **LC-CBM** | **76.90 ± 3.40** | **99.31 ± 0.01** | **84.45 ± 0.06** | **51.03 ± 0.27** |

<p align="center"><img src="assets/interventions.png" width="880" alt="Concept and target accuracy as concepts are intervened on in order of uncertainty: LC-CBM rises fastest on all four datasets"></p>

LC-CBM attains the highest intervention AUC on every dataset. The gain is largest on CUB, where five interventions
raise target accuracy to 96.9%, against 87.5% for SCBM and 76.8% for Hard CBM.

**LC as a plug-in (paper Table 3).** Adding the latent-class layer to CEM (LC-CEM) raises the intervention AUC from
87.45 to 99.25 (CUB), 79.14 to 87.21 (CIFAR-10) and 44.30 to 53.34 (CIFAR-100), and improves concept accuracy and
concept ECE on all three datasets.

**Interpretation.** Each prediction decomposes into concept contributions, and the latent classes group visually
similar species:

<p align="center"><img src="assets/interpretation.png" width="820" alt="(a) The largest concept contributions to the predicted species; (b) test images of different species that share one latent class"></p>

The appendix additionally covers noisy interventions, missing concept labels, label-free (CLIP) concept supervision,
other intervention policies (random, EIG), ablations on $`K`$ and the loss weights, computational cost, ECBM and
concept leakage.

## Repository layout

```
src/cbm.py            models (ConceptModel, --ctype cbm | scbm | mix | cem | lccem) and datasets
src/train.py          training -> results/<tag>.json (validation / test metrics)
src/intervene.py      intervention curves (uncertainty / random policies, optional noisy interventions)
                      -> results/interv/<tag>.json
src/eval_calib.py     per-concept Brier / ECE -> results/calib/<tag>.json
src/prep_*.py         dataset builders -> data/*.npz
configs/selected_<ds>.json   LC-CBM hyper-parameters selected on validation (selected_cem_* = LC-CEM)
raw/*_filtered.txt    concept lists (CIFAR-10: 143, CIFAR-100: 892 concepts); raw/attributes.txt (CUB)
run.sh                train -> interventions -> calibration for one run
download.sh           raw datasets and ImageNet-pretrained ResNet weights
```

Datasets, pretrained weights and checkpoints are not included; they are built with the commands below.

## Usage

Prepare the data (a CUDA GPU is needed for training):

```bash
pip install -r requirements.txt
./download.sh                    # CIFAR-10/100, CUB_200_2011, ImageNet-pretrained ResNet weights
mkdir -p data
python src/prep_synth.py 0       # synthetic data
python src/prep_cub.py           # CUB (112 class-level attributes, Koh et al.)
python src/prep_cifar.py cifar10 # CIFAR-10 + CLIP ViT-B/32 concept labels
python src/prep_cifar.py cifar100
```

Train a model, run the interventions and compute the concept calibration with one command:

```bash
INTERV_ARGS='--policies unc,random' ./run.sh <tag> <train args>
```

| model | train args | `INTERV_ARGS` |
|---|---|---|
| LC-CBM | every key of `configs/selected_<ds>.json["args"]`, as `--key value` | `--policies unc,random` |
| Hard CBM | `--data <ds> --ctype cbm` | `--policies unc,random` |
| Soft CBM | `--data <ds> --ctype cbm --soft 1` | `--policies unc,random` |
| Amortized SCBM | `--data <ds> --ctype scbm` | `--policies unc,random --strategies scbm_ci` |
| Global SCBM | `--data <ds> --ctype scbm --cov global` | `--policies unc,random --strategies scbm_ci` |
| CEM | `--data <ds> --ctype cem` | `--policies unc,random` |
| LC-CEM | every key of `configs/selected_cem_<ds>.json["args"]` | `--policies unc,random` |

For example, LC-CBM on CIFAR-100:

```bash
ARGS=$(python -c "import json;a=json.load(open('configs/selected_cifar100.json'))['args'];print(' '.join(f'--{k} {v}' for k,v in a.items()))")
INTERV_ARGS='--policies unc,random --max_n 100' ./run.sh cifar100_lc $ARGS
```

- `<ds>` is one of `synth, cub, cifar10, cifar100`.
- Argument names: `--alpha` is the concept-loss weight ($`\lambda`$ in the paper), `--aux_head` the auxiliary head-loss
  weight ($`\alpha`$ in the paper), `--K` the number of latent classes, and `--em_init 1` enables the EM initialization.
- Outputs: `results/<tag>.json` (test concept / target accuracy and concept NLL), `results/calib/<tag>.json` (per-concept
  Brier and ECE), `results/interv/<tag>.json` (target accuracy after revealing n concepts; its mean is the intervention AUC).
- Noisy interventions: `src/intervene.py --noise e` flips each revealed concept with probability `e`; with
  `--noise_aware 1`, LC-CBM replaces $`p_{kj}`$ in the class likelihood by $`(1-\varepsilon) p_{kj} + \varepsilon (1-p_{kj})`$,
  so the update stays exact (paper App. C).

## Citation

```bibtex
@article{park2026lccbm,
  title={Latent Class Concept Bottleneck Models},
  author={Park, Seokhun},
  journal={arXiv preprint arXiv:2611.36090},
  year={2026}
}
```
