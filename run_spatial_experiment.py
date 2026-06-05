"""
============================================================================
SPATIAL NEIGHBOR-ADAPTED SCORE EXPERIMENT  (paper Section 8.2)
============================================================================

Pipeline:
  1. Load Pavia-U, normalize whole image, PCA(all pixels) -> latent_dim.
  2. Crop TRAIN and TEST rectangles from the PCA image (rectangles must
     exclude the target class — verified at runtime).
  3. Train the Neighbor-Adapted Score (NAS) model + a global DSM baseline
     on the train crop.
  4. Plant weak targets in the test crop (additive + replacement models).
  5. Score every detector and save metrics, ROC curves, figures.

Saves to  results/spatial_<timestamp>/:
  config.yaml, metrics.json, rocs.json, loss_curves.json
  models/nas.pt, models/dsm.pt, models/pca.pkl
  figures/roc_additive.pdf, roc_replacement.pdf
  figures/auc_bar_additive.pdf, auc_bar_replacement.pdf
  figures/loss_curves.png

Usage:
  python run_spatial_experiment.py --config spatial.yaml
============================================================================
"""

import argparse, os, sys, json, time, pickle
from datetime import datetime

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from final_paper_experiments.data_utils import (
    load_and_normalize, compute_target_signature,
    compute_sigma_from_data, plant_targets,
)
from final_paper_experiments.baselines.detectors import (
    amf, reg_amf, cem, dsm_additive, dsm_replacement, amf_replacement,
    gmm_glrt, gmm_glrt_replacement, dltd, smglrt, exact_glrt_replacement,
)
from final_paper_experiments.models.neighbor_adapted import (
    NeighborAdaptedScore, extract_neighborhoods,
    dsm_loss as nas_dsm_loss, adapted_score_field,
)
from dsm_model import (ScoreNet, dsm_loss, lfi_loss_mode2, compute_scores,
                       compute_lfi_detector_scores_mode2)


def _lrao_score(test_data, model, s, delta=0.01, cutoff=1e-3):
    """LRao Mode-2 detection score."""
    return compute_lfi_detector_scores_mode2(
        model, None, test_data, s, delta_theta=delta, sigma_cutoff=cutoff)


def _auc(lab, sc):
    try:    return float(roc_auc_score(lab, sc))
    except: return float('nan')

def _roc(lab, sc):
    try:
        fpr, tpr, _ = roc_curve(lab, sc)
        return fpr.tolist(), tpr.tolist(), _auc(lab, sc)
    except:
        return [0, 1], [0, 1], float('nan')


def crop_pixels_and_neighbors(img, box, k):
    """img: (H,W,D) numpy.  Returns centers (P,D) and neighbors (P,K,D) tensors."""
    r0, r1, c0, c1 = box
    sub = torch.tensor(img[r0:r1, c0:c1, :], dtype=torch.float32)
    return extract_neighborhoods(sub, k)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='spatial.yaml')
    args = p.parse_args()
    with open(args.config) as f:
        CFG = yaml.safe_load(f)

    # Allow interactive box override via /tmp/spatial_boxes.json
    _boxes = '/tmp/spatial_boxes.json'
    if os.path.exists(_boxes):
        b = json.load(open(_boxes))
        CFG['train_box'] = tuple(b['train_box'])
        CFG['test_box']  = tuple(b['test_box'])
        print(f"Loaded boxes from {_boxes}")

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    t_start = time.time()
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    results_dir = CFG.get('results_dir', 'results')
    run_dir = os.path.join(results_dir, f'spatial_{ts}')
    fig_dir = os.path.join(run_dir, 'figures')
    mdl_dir = os.path.join(run_dir, 'models')
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(mdl_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.dump(CFG, f)
    print(f"Run dir: {run_dir}")

    rng = np.random.default_rng(CFG['seed'])
    torch.manual_seed(CFG['seed'])

    # ---- Load + normalize + PCA ----
    data, gt = load_and_normalize(CFG['dataset'], mode=CFG['norm_mode'])
    H, W, D_RAW = data.shape
    all_flat = data.reshape(-1, D_RAW)
    print(f"Image {H}x{W}x{D_RAW}")

    D   = CFG['latent_dim']
    pca = PCA(n_components=D).fit(all_flat)
    evr = pca.explained_variance_ratio_.sum()
    print(f"PCA {D_RAW}->{D}  explained variance={evr:.4f}")
    pca_img = pca.transform(all_flat).reshape(H, W, D).astype(np.float32)
    with open(os.path.join(mdl_dir, 'pca.pkl'), 'wb') as f:
        pickle.dump(pca, f)

    # Target signature (unit-norm mean of target pixels in PCA space)
    gt_flat = gt.flatten()
    tgt_pca = pca.transform(all_flat[gt_flat == CFG['target_cls']])
    assert len(tgt_pca) > 0, f"No pixels for target class {CFG['target_cls']}"
    s = compute_target_signature(tgt_pca)

    # Sanity check: rectangles must not contain the target class
    for name, box in [('train_box', CFG['train_box']), ('test_box', CFG['test_box'])]:
        r0, r1, c0, c1 = box
        if np.any(gt[r0:r1, c0:c1] == CFG['target_cls']):
            print(f"  WARNING: {name} {box} contains target class {CFG['target_cls']} pixels!")

    # ---- Crop + subsample ----
    k = CFG['k']
    tr_centers, tr_neigh = crop_pixels_and_neighbors(pca_img, CFG['train_box'], k)
    te_centers, te_neigh = crop_pixels_and_neighbors(pca_img, CFG['test_box'],  k)
    print(f"train: {tr_centers.shape[0]} px  |  test: {te_centers.shape[0]} px")

    def subsample(centers, neigh, n):
        if centers.shape[0] <= n:
            return centers, neigh
        idx = rng.choice(centers.shape[0], n, replace=False)
        return centers[idx], neigh[idx]

    tr_centers, tr_neigh = subsample(tr_centers, tr_neigh, CFG['train_n'])
    te_centers, te_neigh = subsample(te_centers, te_neigh, CFG['test_n'])

    # ---- Plant targets ----
    test_clean = te_centers.numpy()
    test_sets  = {}
    for tm in ('additive', 'replacement'):
        planted, labels, _ = plant_targets(
            test_clean, s, CFG['amplitude'], CFG['target_fraction'],
            model=tm, seed=CFG['seed'])
        test_sets[tm] = (planted, labels)
    print(f"Planted {int(test_sets['additive'][1].sum())} targets "
          f"(amplitude={CFG['amplitude']})")

    train_flat = tr_centers.numpy()
    sigma = compute_sigma_from_data(pca.transform(all_flat), CFG['dsm_sigma_rho'])
    baseline_loss = D / (sigma ** 2)
    print(f"sigma={sigma:.5f}  baseline_loss={baseline_loss:.2f}")

    loss_curves = {}

    # ---- Train NAS ----
    print("\n[NAS] training ...")
    nas = NeighborAdaptedScore(D, M=CFG['M'], hidden=CFG['nas_hidden'],
                               k=k, lam_init=CFG['nas_lambda'],
                               learn_lambda=CFG['nas_learn_lambda'])
    opt = torch.optim.Adam(nas.parameters(), lr=CFG['lr'],
                           weight_decay=CFG['weight_decay'])
    P, bs = tr_centers.shape[0], CFG['nas_batch']
    nas_hist = []
    for ep in tqdm(range(1, CFG['nas_epochs'] + 1), desc='NAS', dynamic_ncols=True):
        perm = torch.randperm(P); tot = 0.0; nb = 0
        for i in range(0, P, bs):
            sel  = perm[i:i+bs]
            loss = nas_dsm_loss(nas, tr_centers[sel], tr_neigh[sel], sigma)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        nas_hist.append(tot / nb)
    loss_curves['NAS'] = nas_hist
    torch.save({'state_dict': nas.state_dict(), 'cfg': CFG},
               os.path.join(mdl_dir, 'nas.pt'))
    print(f"   final lambda = {float(nas.lam):.4f}")

    # ---- Train DSM ----
    print("\n[DSM] training ...")
    dsm = ScoreNet(D, list(CFG['dsm_hidden']), CFG['activation'])
    optd = torch.optim.Adam(dsm.parameters(), lr=CFG['lr'],
                            weight_decay=CFG['weight_decay'])
    Xtr = torch.tensor(train_flat, dtype=torch.float32)
    dsm_hist = []
    for ep in tqdm(range(1, CFG['dsm_epochs'] + 1), desc='DSM', dynamic_ncols=True):
        perm = torch.randperm(len(Xtr)); tot = 0.0; nb = 0
        for i in range(0, len(Xtr), CFG['batch_size']):
            b = Xtr[perm[i:i+CFG['batch_size']]]
            loss = dsm_loss(dsm, b, sigma)
            optd.zero_grad(); loss.backward(); optd.step()
            tot += loss.item(); nb += 1
        dsm_hist.append(tot / nb)
    loss_curves['DSM'] = dsm_hist
    dsm.eval()
    torch.save({'state_dict': dsm.state_dict(), 'cfg': CFG},
               os.path.join(mdl_dir, 'dsm.pt'))

    # ---- (optional) Train LRao ----
    lrao = None
    if CFG.get('run_lrao', False):
        print("\n[LRao] training ...")
        for detach in (False, True):
            try:
                torch.manual_seed(CFG['seed'])
                lrao = ScoreNet(D, list(CFG['dsm_hidden']), CFG['activation'])
                optl = torch.optim.Adam(lrao.parameters(), lr=CFG['lr'],
                                        weight_decay=CFG['weight_decay'])
                lr_hist = []
                for ep in tqdm(range(1, CFG['lrao_epochs'] + 1),
                               desc=f'LRao(detach={detach})', dynamic_ncols=True):
                    perm = torch.randperm(len(Xtr)); tot = 0.0; nb = 0
                    for i in range(0, len(Xtr), CFG['batch_size']):
                        b    = Xtr[perm[i:i+CFG['batch_size']]]
                        loss = lfi_loss_mode2(lrao, b, CFG['lfi_delta'],
                                              CFG['lfi_cutoff'], detach_sigma=detach)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("non-finite LRao loss")
                        optl.zero_grad(); loss.backward(); optl.step()
                        tot += loss.item(); nb += 1
                    lr_hist.append(-tot / nb)
                loss_curves['LRao'] = lr_hist
                lrao.eval()
                torch.save({'state_dict': lrao.state_dict(), 'cfg': CFG,
                            'detach_sigma': detach},
                           os.path.join(mdl_dir, 'lrao.pt'))
                break
            except Exception as e:
                print(f"   [warn] LRao (detach={detach}) failed: {e}")
                lrao = None

    json.dump(loss_curves,
              open(os.path.join(run_dir, 'loss_curves.json'), 'w'), indent=2)

    # ---- Evaluate ----
    print("\n[EVAL] scoring ...")
    psi_tr = adapted_score_field(nas, tr_centers, tr_neigh, sigma,
                                  n_mc=CFG['nas_mc']).numpy()
    z_bar = psi_tr.mean(0)
    C     = np.cov(psi_tr, rowvar=False)
    norm_add = np.sqrt(max(float(s @ C @ s), 1e-12))
    r_tr  = (psi_tr * (train_flat - s)).sum(1)
    r_bar, r_std = r_tr.mean(), r_tr.std() + 1e-12

    metrics = {'additive': {}, 'replacement': {}}
    rocs    = {'additive': {}, 'replacement': {}}

    for tm in ('additive', 'replacement'):
        planted, labels = test_sets[tm]
        td = planted

        def safe(name, fn):
            try:    return fn()
            except Exception as e:
                print(f"   [warn] {name}: {e}")
                return np.full(len(labels), np.nan)

        jobs = {}
        if tm == 'additive':
            jobs['AMF']      = lambda: amf(td, train_flat, s)
            jobs['Reg-AMF']  = lambda: reg_amf(td, train_flat, s, sigma)
            jobs['CEM']      = lambda: cem(td, train_flat, s)
            jobs['GMM-GLRT'] = lambda: gmm_glrt(td, train_flat, s, K=CFG['gmm_K'])
            jobs['DLTD']     = lambda: dltd(td, train_flat, s, K=CFG['gmm_K'])
            jobs['SMGLRT']   = lambda: smglrt(td, train_flat, s, K=CFG['gmm_K'])
            jobs['DSM']      = lambda: dsm_additive(td, train_flat, dsm, s)
            if lrao is not None:
                jobs['LRao'] = lambda: _lrao_score(td, lrao, s)
        else:
            jobs['AMF-rep']      = lambda: amf_replacement(td, train_flat, s)
            jobs['CEM']          = lambda: cem(td, train_flat, s)
            jobs['GMM-GLRT-rep'] = lambda: gmm_glrt_replacement(
                td, train_flat, s, K=CFG['gmm_K'],
                theta_max=CFG['gmm_theta_max'],
                theta_steps=CFG['gmm_theta_steps'])
            jobs['DLTD']         = lambda: dltd(td, train_flat, s, K=CFG['gmm_K'])
            jobs['SMGLRT']       = lambda: smglrt(td, train_flat, s, K=CFG['gmm_K'])
            jobs['Exact-GLRT']   = lambda: exact_glrt_replacement(td, train_flat, s)
            jobs['DSM-rep']      = lambda: dsm_replacement(td, train_flat, dsm, s)
            if lrao is not None:
                jobs['LRao'] = lambda: _lrao_score(td, lrao, s)

        scores_dict = {name: safe(name, fn) for name, fn in jobs.items()}

        # NAS score
        def nas_score():
            psi_te = adapted_score_field(nas,
                         torch.tensor(td, dtype=torch.float32),
                         te_neigh, sigma, n_mc=CFG['nas_mc']).numpy()
            if tm == 'additive':
                return -((psi_te - z_bar) @ s) / norm_add
            return ((psi_te * (td - s)).sum(1) - r_bar) / r_std

        scores_dict['NAS'] = safe('NAS', nas_score)

        for det, sc in scores_dict.items():
            metrics[tm][det] = _auc(labels, sc)
            rocs[tm][det]    = _roc(labels, sc)
        print(f"  [{tm}]  " +
              "  ".join(f"{k}={metrics[tm][k]:.3f}" for k in scores_dict))

    json.dump(metrics, open(os.path.join(run_dir, 'metrics.json'), 'w'), indent=2)
    json.dump(rocs,    open(os.path.join(run_dir, 'rocs.json'),    'w'))

    # ---- Figures ----
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    nplots = len(loss_curves)
    fig, axes = plt.subplots(1, nplots, figsize=(4.2 * nplots, 3.2))
    if nplots == 1: axes = [axes]
    for ax, (name, h) in zip(axes, loss_curves.items()):
        ax.plot(h); ax.set_title(f'{name}'); ax.set_xlabel('epoch'); ax.grid(alpha=.3)
        ax.set_ylabel('tr(J*)' if name == 'LRao' else 'loss')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'loss_curves.png'), dpi=130)
    plt.close(fig)

    for tm in ('additive', 'replacement'):
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        for det, (fpr, tpr, au) in rocs[tm].items():
            lw = 2.5 if det == 'NAS' else 1.3
            ax.plot(fpr, tpr, lw=lw, label=f'{det} ({au:.3f})')
        ax.plot([0,1],[0,1],'k--',lw=.7)
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
        ax.set_title(f'ROC — {tm}')
        ax.legend(fontsize=7, loc='lower right'); ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f'roc_{tm}.pdf')); plt.close(fig)

        dets = list(metrics[tm].keys())
        vals = [metrics[tm][d] for d in dets]
        colors = ['#d62728' if d == 'NAS' else '#888888' for d in dets]
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.bar(range(len(dets)), vals, color=colors)
        ax.set_xticks(range(len(dets)))
        ax.set_xticklabels(dets, rotation=40, ha='right', fontsize=8)
        ax.set_ylabel('AUC'); ax.set_ylim(0.45, 1.0)
        ax.axhline(0.5, color='k', lw=.5)
        ax.set_title(f'AUC — {tm}  (NAS in red)'); ax.grid(alpha=.3, axis='y')
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f'auc_bar_{tm}.pdf')); plt.close(fig)

    print(f"\nDone in {(time.time()-t_start)/60:.1f} min.  Results -> {run_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
