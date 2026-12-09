"""Regenerate every figure in the report from the saved experiment outputs.

Run from anywhere:  python report/make_figures.py
Inputs  : ../fc_results, ../cnn_results, ../task2a_outputs, ../task2b_outputs
          data/*.csv  (training logs parsed from the notebook's printed output)
Outputs : figures/*.pdf, plus a printed summary of the numbers quoted in the tables.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = HERE / "figures"
DATA = HERE / "data"
R2B = ROOT / "task2b_outputs"
FIG.mkdir(exist_ok=True)

CLASSES = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
           'diningtable', 'dog', 'flower', 'horse', 'motorbike', 'person', 'sheep', 'sofa', 'train',
           'tvmonitor']
# Grouped order for the similarity matrices: vehicles | animals | indoor objects | person | flower
GROUPED = ['aeroplane', 'bicycle', 'boat', 'bus', 'car', 'motorbike', 'train',
           'bird', 'cat', 'cow', 'dog', 'horse', 'sheep',
           'bottle', 'chair', 'diningtable', 'sofa', 'tvmonitor', 'person', 'flower']

# Palette: validated categorical slots (blue, orange, aqua, violet) + neutral ink
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID, AXIS, CHANCE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8c8c8c"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6.2,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", color=INK)


def chance_line(ax, y, label="chance"):
    ax.axhline(y, color=CHANCE, lw=0.8, ls=":")
    ax.text(ax.get_xlim()[1], y, f" {label}", color=INK2, va="center", ha="left", fontsize=5.8)


# ----------------------------------------------------------------------------- retrieval metric
def retrieval_eval(q_emb, c_emb, q_cap, c_cap, q_cls, c_cls, ks=(1, 3, 5), chunk=256):
    """Same computation as the notebook's retrieval_eval (cell 42)."""
    Q, M = len(q_emb), len(c_emb)
    ranks = np.arange(1, M + 1)
    out = {"top1": np.zeros(Q, int), "ap_inst": np.zeros(Q), "ap_cls": np.zeros(Q)}
    for s in range(0, Q, chunk):
        e = min(s + chunk, Q)
        order = np.argsort(-(q_emb[s:e] @ c_emb.T), axis=1, kind="stable")
        out["top1"][s:e] = order[:, 0]
        for name, q_id, c_id in (("inst", q_cap, c_cap), ("cls", q_cls, c_cls)):
            rel = c_id[order] == q_id[s:e, None]
            prec = np.cumsum(rel, axis=1) / ranks
            out[f"ap_{name}"][s:e] = (prec * rel).sum(axis=1) / np.maximum(rel.sum(axis=1), 1)
    return out


# ============================================================================ Figure: Task 1
def fig_task1():
    fc = pd.read_csv(DATA / "task1_fc_log.csv")
    cnn = pd.read_csv(DATA / "task1_cnn_log.csv")
    variants = [("cnn_transformer_subject", "per-subject heads", BLUE),
                ("cnn_transformer_shared", "shared head", ORANGE),
                ("cnn_transformer_subject_no_wd", "per-subject, no WD", AQUA),
                ("cnn_transformer_subject_aug", "per-subject, augment", VIOLET)]

    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.95))
    ax = axs[0]
    ax.plot(fc.epoch, fc.train_acc, color=BLUE, ls="--", label="train (train mode)")
    ax.plot(fc.epoch, fc.val_acc, color=BLUE, label="validation")
    best = fc.val_acc.idxmax()
    ax.plot(fc.epoch[best], fc.val_acc[best], "o", ms=3.5, color=BLUE, mec="white", mew=0.7)
    ax.annotate(f"best val {fc.val_acc[best]:.2f}%\n(epoch {fc.epoch[best]})", (fc.epoch[best], fc.val_acc[best]),
                xytext=(-40, 16), textcoords="offset points", fontsize=5.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 62)
    chance_line(ax, 5)
    ax.set_xlabel("epoch (= one full-batch step)"); ax.set_ylabel("accuracy (%)")
    ax.legend(loc="upper left", fontsize=5.6)
    panel(ax, "a", "FC baseline")

    for ax, col, title, letter in [(axs[1], "train_acc", "CNN-T: training acc.", "b"),
                                   (axs[2], "val_acc", "CNN-T: validation acc.", "c")]:
        for key, label, color in variants:
            d = cnn[cnn.variant == key]
            ax.plot(d.epoch, d[col], color=color, label=label, lw=1.0,
                    ls=(0, (3, 1.5)) if key.endswith("no_wd") else "-")
            if col == "val_acc":
                b = d[col].idxmax()
                ax.plot(d.epoch[b], d[col][b], "o", ms=3.2, color=color, mec="white", mew=0.6)
        ax.set_xlim(0, 40); ax.set_xlabel("epoch")
        panel(ax, letter, title)
    axs[1].set_ylim(0, 65); axs[1].legend(loc="upper left", fontsize=5.4, handlelength=1.6)
    axs[2].set_ylim(3, 10.5)
    chance_line(axs[1], 5); chance_line(axs[2], 5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "task1_curves.pdf"); plt.close(fig)


def fig_confusion():
    mats = [("FC baseline (test 9.73%)", np.load(ROOT / "fc_results" / "confusion.npy")),
            ("CNN-T shared head (test 9.37%)", np.load(ROOT / "cnn_results" / "shared_confusion.npy"))]
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 2.35))
    vmax = 0.25
    for ax, (title, cm), letter in zip(axs, mats, "ab"):
        rates = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(rates, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_xticks(range(20)); ax.set_xticklabels(CLASSES, rotation=90, fontsize=4.6)
        ax.set_yticks(range(20)); ax.set_yticklabels(CLASSES, fontsize=4.6)
        ax.grid(False); ax.set_xlabel("predicted class"); ax.set_ylabel("true class" if letter == "a" else "")
        if letter == "b":
            ax.set_yticklabels([])
        for s in ax.spines.values():
            s.set_visible(False)
        panel(ax, letter, title)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("fraction of true class", fontsize=6); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5)
    fig.savefig(FIG / "task1_confusion.pdf"); plt.close(fig)


# ============================================================================ Figure: Task 2B dynamics
MAIN_2B = [("frozen_clip", "frozen CLIP", BLUE), ("lora_clip", "LoRA CLIP", ORANGE),
           ("partial_clip", "partial CLIP, lr 1e-5", AQUA), ("partial_clip_lr1e4", "partial CLIP, lr 1e-4", VIOLET)]


def fig_task2b_dynamics():
    log = pd.read_csv(DATA / "task2b_val_class_map.csv")
    fig, axs = plt.subplots(1, 3, figsize=(5.5, 1.85))
    for key, label, color in MAIN_2B:
        h = pd.read_csv(R2B / key / "history.csv")
        m = log[log.experiment == key]
        axs[0].plot(h.epoch, h.train_total, color=color, label=label, lw=1.0)
        axs[1].plot(h.epoch, h.val_total, color=color, lw=1.0)
        axs[2].plot(m.epoch, m.val_class_map, color=color, lw=1.0)
        b = m.val_class_map.values.argmax()
        axs[2].plot(m.epoch.values[b], m.val_class_map.values[b], "o", ms=3.5, color=color, mec="white", mew=0.7)
    axs[0].legend(loc="lower left", fontsize=5.6)
    for ax, (letter, title, yl) in zip(axs, [("a", "training loss", "total loss"),
                                             ("b", "validation loss", "total loss"),
                                             ("c", "validation class-aware MAP", "MAP")]):
        ax.set_xlim(1, 20); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("epoch"); ax.set_ylabel(yl)
        panel(ax, letter, title)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "task2b_dynamics.pdf"); plt.close(fig)


NAMES_2B = {"projection_only": "projector only (EEG enc. frozen)", "frozen_clip": "frozen CLIP (full loss)",
            "lora_clip": "LoRA CLIP, lr 1e-4", "lora_clip_lr1e5": "LoRA CLIP, lr 1e-5",
            "partial_clip": "partial CLIP, lr 1e-5", "partial_clip_lr1e4": "partial CLIP, lr 1e-4",
            "no_kd": "frozen, $-$KD", "standard_infonce": "frozen, standard InfoNCE",
            "no_classification": "frozen, $-$classification", "no_cosine": "frozen, $-$cosine",
            "no_contrastive": "frozen, $-$contrastive"}


def task2b_stats():
    cat = pd.read_csv(R2B / "image_caption_catalog.csv")
    cls = cat.class_id.values
    rows, geo = [], []
    for key in NAMES_2B:
        d = np.load(R2B / key / "test_embeddings.npz")
        eeg, ct, cid, qid = d["eeg"], d["candidate_text"], d["candidate_ids"], d["query_ids"]
        r = retrieval_eval(eeg, ct, qid, cid, cls[qid], cls[cid])
        perm = np.random.default_rng(0).permutation(len(eeg))     # notebook's permutation chance
        c = retrieval_eval(eeg[perm], ct, qid, cid, cls[qid], cls[cid])
        diff = r["ap_cls"] - c["ap_cls"]
        rng = np.random.default_rng(1)
        boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(key=key, model=r["ap_cls"].mean(), chance=c["ap_cls"].mean(),
                         gap=diff.mean(), lo=lo, hi=hi))
        S = ct @ ct.T; iu = np.triu_indices(len(ct), 1); same = (cls[cid][:, None] == cls[cid][None, :])[iu]
        vals = S[iu]
        # hubness from the notebook's own saved top-1 retrievals (identical up to float tie-breaking)
        saved = pd.read_csv(R2B / key / "test_per_query.csv")
        counts = saved.retrieved_image_id.value_counts().values
        geo.append(dict(key=key, text_cos=vals.mean(), within=vals[same].mean(), between=vals[~same].mean(),
                        mean_eeg_norm=np.linalg.norm(eeg.mean(0)), n_unique_top1=(counts > 0).sum(),
                        top1_share=counts.max() / len(eeg), top10_share=counts[:10].sum() / len(eeg),
                        counts=np.sort(counts)[::-1]))
    return pd.DataFrame(rows), geo


# ============================================================================ Figure: bonus
def class_centroid_sim(emb, labels):
    order = [CLASSES.index(c) for c in GROUPED]
    C = np.stack([emb[labels == k].mean(0) for k in order])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    S = C @ C.T
    np.fill_diagonal(S, np.nan)
    return S


def spearman(a, b):
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return np.corrcoef(ra, rb)[0, 1]


def fig_bonus(geo):
    cat = pd.read_csv(R2B / "image_caption_catalog.csv"); cls = cat.class_id.values
    T = np.load(R2B / "frozen_clip_targets_full.npz", allow_pickle=True)["texts"]
    d = np.load(R2B / "frozen_clip" / "test_embeddings.npz")
    St = class_centroid_sim(T, cls)
    Se = class_centroid_sim(d["eeg"], cls[d["query_ids"]])
    iu = np.triu_indices(20, 1)
    rho = spearman(St[iu], Se[iu])
    rng = np.random.default_rng(0)
    null = np.array([spearman(St[np.ix_(p, p)][iu], Se[iu]) for p in (rng.permutation(20) for _ in range(2000))])
    pval = (null >= rho).mean()

    fig = plt.figure(figsize=(5.5, 2.05))
    boxes = [[0.075, 0.25, 0.235, 0.62], [0.355, 0.25, 0.235, 0.62]]
    for j, (S, title) in enumerate([(St, "CLIP text embeddings"), (Se, "EEG embeddings (frozen CLIP)")]):
        ax = fig.add_axes(boxes[j])
        im = ax.imshow(S, cmap="Blues", vmin=np.nanmin(S), vmax=np.nanmax(S))
        ax.set_xticks(range(20)); ax.set_yticks(range(20))
        ax.set_xticklabels(GROUPED, rotation=90, fontsize=4.4)
        ax.set_yticklabels(GROUPED if j == 0 else [], fontsize=4.4)
        ax.tick_params(length=1.5, pad=1)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for b in (6.5, 12.5, 17.5):
            ax.axhline(b, color="white", lw=0.8); ax.axvline(b, color="white", lw=0.8)
        cax = fig.add_axes([boxes[j][0] + boxes[j][2] + 0.006, boxes[j][1], 0.008, boxes[j][3]])
        cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=4.6, length=1.5, pad=1)
        cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f" if j else "%.1f"))
        ax.set_title(f"({'ab'[j]}) {title}", loc="left", color=INK, fontsize=6.6)
    ax = fig.add_axes([0.74, 0.25, 0.25, 0.62])
    for key, label, color in [("frozen_clip", "frozen CLIP", BLUE), ("lora_clip", "LoRA CLIP", ORANGE),
                              ("no_contrastive", "frozen, $-$contrastive", VIOLET)]:
        g = next(g for g in geo if g["key"] == key)
        c = g["counts"]; c = c[c > 0]
        ax.loglog(np.arange(1, len(c) + 1), c, color=color, lw=1.1, label=f"{label} ({len(c)})")
    ax.set_xlabel("caption rank"); ax.set_ylabel("top-1 retrievals")
    ax.legend(loc="lower left", fontsize=5.0, handlelength=1.2)
    ax.set_title("(c) Hubness of top-1 retrieval", loc="left", color=INK, fontsize=6.6)
    fig.savefig(FIG / "bonus_structure.pdf"); plt.close(fig)
    print(f"[bonus] RSA Spearman(CLIP text, EEG) = {rho:.3f}, permutation p = {pval:.3f}")


if __name__ == "__main__":
    fig_task1()
    fig_confusion()
    fig_task2b_dynamics()
    stats, geo = task2b_stats()
    fig_bonus(geo)
    pd.set_option("display.width", 200)
    print(stats.round(4).to_string(index=False))
    print(pd.DataFrame([{k: v for k, v in g.items() if k != "counts"} for g in geo]).round(3).to_string(index=False))
    print("figures written to", FIG)
