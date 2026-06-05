# HSI Score-Based Detection

Code for the experiments in **"Rao via Score: Score-Based Anomaly Detection for Hyperspectral Imaging"**.

Score matching is used to learn the background score function ψ(x) ≈ ∇log p(x), which is then plugged into the locally-most-powerful (LMP) test for both additive and replacement target models. We compare against classical baselines (AMF, Reg-AMF, CEM, GMM-GLRT, Exact-GLRT, DLTD, SMGLRT) on the Pavia University hyperspectral dataset.

---

## Setup

```bash
pip install -r requirements.txt
```

Download the dataset (see [data/README.md](data/README.md)) and place it at `data/pavia-u.mat`.

---

## Experiments

### 1. IID single-class
Background = asphalt (class 2), target = trees (class 1).  
Classical baselines in raw 103-D; DSM and LRao in PCA-d and linear AE-d spaces.  
Sweeps over `n_train ∈ {20,40,60,100,200,500,1000,2000,4000}` and `latent_dim ∈ {4,5,8,12}`.

```bash
python run_iid_single.py --config iid_single.yaml
```

Results → `results/iid_single_<timestamp>/`

---

### 2. IID multiclass
Same pipeline but background = union of all non-target classes (heterogeneous).

```bash
python run_iid_multi.py --config iid_multi.yaml
```

Results → `results/iid_multi_<timestamp>/`

---

### 3. Spatial — Neighbor-Adapted Score (NAS)
Trains a spatially-aware score model that adapts its linear head to each pixel's local neighborhood via closed-form ridge regression.

```bash
python run_spatial_experiment.py --config spatial.yaml
```

Results → `results/spatial_<timestamp>/`

---

## Output structure

Each run saves:

```
results/<experiment>_<timestamp>/
├── config.yaml          # resolved config
├── metrics.json         # AUC for every detector × target model
├── loss_curves.json     # per-epoch training losses
├── scores.npz           # per-pixel scores + labels (IID only)
├── models/              # trained model weights + PCA object
└── figures/
    ├── auc_vs_n_*.pdf   # AUC vs training samples (IID)
    ├── roc_*.pdf        # ROC curves
    └── loss_curves.png  # training convergence
```

---

## Re-plotting from saved scores

```python
import numpy as np, json
from sklearn.metrics import roc_auc_score

scores = np.load('results/iid_single_<ts>/scores.npz')
labels = scores['labels_additive']
amf_scores = scores['classical/AMF_n4000_additive']
print(f"AMF AUC: {roc_auc_score(labels, amf_scores):.3f}")
```

---

## Requirements

See `requirements.txt`. All standard scientific Python — no GPU required (runs on CPU, ~3 hours for the full IID sweep).

---

## Citation

```
@article{rao_via_score,
  title   = {Rao via Score: Score-Based Anomaly Detection for Hyperspectral Imaging},
  author  = {...},
  year    = {2026}
}
```
