"""Visualisasi cara kerja Random Forest pada proyek gestur tangan.

Script ini memakai ``dataset/gestures.csv`` dan ``gesture_model.joblib`` yang
sudah ada, lalu menyimpan 6 gambar ke folder ``forest_visuals/``:

  1_satu_pohon.png         Satu decision tree utuh (pertanyaan ya/tidak per node)
  2_beberapa_pohon.png     4 pohon berbeda dari hutan yang sama
  3_jalur_keputusan.png    Perjalanan SATU sampel di dalam SATU pohon (jalur merah)
  4_voting_pohon.png       Suara 200 pohon untuk 1 sampel tiap gestur
  5_keragaman_hutan.png    Kenapa pohon-pohonnya beda: bootstrap, fitur akar, kedalaman
  6_batas_keputusan_2d.png 1 pohon vs 10 pohon vs 200 pohon (data diproyeksikan ke 2D)

Cara pakai (letakkan file ini sefolder dengan gesture_utils.py):
    python visualize_forest.py
    python visualize_forest.py --no-show            # hanya simpan gambar
    python visualize_forest.py --tree 5 --seed 3    # pohon ke-5, sampel acak lain
"""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

import gesture_utils as gu

LANDMARK_NAMES = [
    "Wrist",
    "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb tip",
    "Index MCP", "Index PIP", "Index DIP", "Index tip",
    "Middle MCP", "Middle PIP", "Middle DIP", "Middle tip",
    "Ring MCP", "Ring PIP", "Ring DIP", "Ring tip",
    "Pinky MCP", "Pinky PIP", "Pinky DIP", "Pinky tip",
]
FEATURE_NAMES = [f"{LANDMARK_NAMES[i // 3]} {'xyz'[i % 3]}" for i in range(63)]
CLASS_COLORS = {
    "idle": "#8c8c8c",
    "next_track": "#4C78A8",
    "play_pause": "#54A24B",
    "prev_track": "#F58518",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset", default=gu.DATASET_PATH)
    parser.add_argument("--model", default=gu.MODEL_PATH)
    parser.add_argument("--output-dir", default=gu.BASE_DIR / "forest_visuals")
    parser.add_argument("--tree", type=int, default=0,
                        help="Nomor pohon yang digambar di gambar 1 dan 3")
    parser.add_argument("--max-depth", type=int, default=4,
                        help="Kedalaman maksimum pohon yang digambar di gambar 1")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed untuk memilih sampel contoh")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Harus sama dengan train_model.py")
    parser.add_argument("--no-show", action="store_true",
                        help="Hanya simpan gambar, jangan buka jendela")
    return parser.parse_args()


def load_data(path):
    df = pd.read_csv(path).dropna()
    cols = [c for c in df.columns if c != "label"]
    return df[cols].to_numpy(dtype=np.float64), df["label"].astype(str).to_numpy()


def pick_samples(X_test, y_test, classes, seed):
    """Ambil satu sampel uji acak untuk tiap gestur."""
    rng = np.random.default_rng(seed)
    picked = {}
    for c in classes:
        idx = np.where(y_test == c)[0]
        picked[c] = X_test[rng.choice(idx)].reshape(1, -1)
    return picked


def tree_predict_label(tree, x, classes):
    """Prediksi satu pohon -> nama kelas (pohon di forest memakai label angka)."""
    k = int(tree.predict(x.astype(np.float32))[0])
    return classes[k]


# --------------------------------------------------------------------------- #
# 1. Satu pohon utuh
# --------------------------------------------------------------------------- #
def fig_single_tree(model, classes, tree_idx, max_depth):
    tree = model.estimators_[tree_idx]
    fig, ax = plt.subplots(figsize=(max(14, tree.get_n_leaves() * 1.8), 8))
    plot_tree(tree, feature_names=FEATURE_NAMES, class_names=list(classes),
              filled=True, rounded=True, fontsize=9, max_depth=max_depth, ax=ax)
    ax.set_title(
        f"Pohon ke-{tree_idx} dari {len(model.estimators_)} pohon "
        f"(kedalaman asli {tree.get_depth()}, {tree.tree_.node_count} node)\n"
        "Tiap kotak = 1 pertanyaan 'fitur <= batas?'  |  kiri = Ya, kanan = Tidak  |  "
        "warna = kelas dominan",
        fontsize=12)
    fig.tight_layout()
    return fig, "1_satu_pohon.png"


# --------------------------------------------------------------------------- #
# 2. Beberapa pohon berbeda
# --------------------------------------------------------------------------- #
def fig_tree_grid(model, classes):
    fig, axes = plt.subplots(2, 2, figsize=(22, 13))
    for ax, i in zip(axes.ravel(), range(4)):
        tree = model.estimators_[i]
        plot_tree(tree, feature_names=FEATURE_NAMES, class_names=list(classes),
                  filled=True, rounded=True, fontsize=6, max_depth=3, ax=ax)
        ax.set_title(f"Pohon #{i}  (root: {FEATURE_NAMES[tree.tree_.feature[0]]})",
                     fontsize=12)
    fig.suptitle("4 pohon dari hutan yang sama: pertanyaannya berbeda-beda "
                 "karena tiap pohon dilatih dari data & fitur acak yang berbeda",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, "2_beberapa_pohon.png"


# --------------------------------------------------------------------------- #
# 3. Jalur keputusan satu sampel di satu pohon
# --------------------------------------------------------------------------- #
def fig_decision_path(model, classes, tree_idx, sample_label, x):
    tree = model.estimators_[tree_idx]
    t = tree.tree_
    x32 = x.astype(np.float32)
    path_nodes = tree.decision_path(x32).indices.tolist()

    lines = [f"Sampel nyata: gestur '{sample_label}'", ""]
    for node in path_nodes:
        if t.children_left[node] == t.children_right[node]:  # daun
            lines.append(f"-> Sampai di daun (node {node}): pohon ini memilih "
                         f"'{tree_predict_label(tree, x, classes)}'")
            break
        feat, thr = t.feature[node], t.threshold[node]
        val = x32[0, feat]
        yes = val <= thr
        lines.append(f"Node {node}: {FEATURE_NAMES[feat]} = {val:+.3f} "
                     f"{'<=' if yes else '> '} {thr:+.3f} ?  "
                     f"{'YA  -> ke kiri' if yes else 'TIDAK -> ke kanan'}")

    fig, (ax, ax_txt) = plt.subplots(
        2, 1, figsize=(max(14, tree.get_n_leaves() * 1.8), 12),
        gridspec_kw={"height_ratios": [3, 1.3]})
    anns = plot_tree(tree, feature_names=FEATURE_NAMES, class_names=list(classes),
                     filled=True, rounded=True, fontsize=8, ax=ax)
    # Anotasi juga berisi label "True"/"False"; ambil hanya kotak node.
    # Urutan kotak node sama dengan nomor node (pre-order).
    node_anns = [a for a in anns if "samples" in a.get_text()]
    if len(node_anns) == t.node_count:
        for node in path_nodes:
            patch = node_anns[node].get_bbox_patch()
            patch.set_edgecolor("red")
            patch.set_linewidth(4)
    ax.set_title(f"Jalur keputusan (kotak merah) satu sampel di pohon #{tree_idx}",
                 fontsize=13)
    ax_txt.axis("off")
    ax_txt.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=10)
    fig.tight_layout()
    return fig, "3_jalur_keputusan.png"


# --------------------------------------------------------------------------- #
# 4. Voting semua pohon
# --------------------------------------------------------------------------- #
def fig_voting(model, classes, samples):
    n_trees = len(model.estimators_)

    # 4 sampel nyata + 2 sampel campuran buatan (rata-rata dua gestur) supaya
    # terlihat contoh ketika pohon-pohon TIDAK sepakat.
    panels = [(f"Gestur asli: {lbl}", x) for lbl, x in samples.items()]
    blends = [("next_track", "play_pause"), ("prev_track", "idle")]
    for c1, c2 in blends:
        if c1 in samples and c2 in samples:
            mix = 0.5 * samples[c1] + 0.5 * samples[c2]
            panels.append((f"Campuran buatan: 50% {c1} + 50% {c2}", mix))

    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, x) in zip(axes, panels):
        votes = [tree_predict_label(t, x, classes) for t in model.estimators_]
        counts = [votes.count(c) for c in classes]
        bars = ax.bar(classes, counts, color=[CLASS_COLORS.get(c, "#999") for c in classes])
        for b, c in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, c + 2, str(c),
                    ha="center", fontsize=10)
        proba = model.predict_proba(x)[0]
        final = classes[int(np.argmax(proba))]
        ax.set_ylim(0, n_trees * 1.2)
        ax.set_ylabel("Jumlah pohon")
        ax.tick_params(axis="x", rotation=20)
        ax.set_title(f"{title}\nHasil hutan: {final} (yakin {proba.max():.0%})",
                     fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Voting {n_trees} pohon: tiap pohon memberi 1 suara, kelas terbanyak menang\n"
                 "Sampel nyata biasanya disepakati hampir semua pohon; sampel campuran "
                 "(bukan pose tangan asli) membuat suara terbelah\n"
                 "(scikit-learn sebenarnya merata-ratakan probabilitas tiap pohon; "
                 "hasilnya hampir selalu sama dengan voting)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, "4_voting_pohon.png"


# --------------------------------------------------------------------------- #
# 5. Keragaman hutan
# --------------------------------------------------------------------------- #
def fig_diversity(model, n_train):
    trees = model.estimators_
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # (a) fitur di akar tiap pohon
    roots = pd.Series([FEATURE_NAMES[t.tree_.feature[0]] for t in trees])
    top = roots.value_counts().head(10).sort_values()
    axes[0].barh(top.index, top.values, color="#B279A2")
    axes[0].set_title("Fitur yang dipakai di akar pohon\n(tiap pohon bisa mulai dari pertanyaan beda)")
    axes[0].set_xlabel("Jumlah pohon")
    axes[0].tick_params(axis="y", labelsize=8)

    # (b) bootstrap: baris unik yang dilihat tiap pohon
    try:
        unique_rows = [len(np.unique(s)) for s in model.estimators_samples_]
        axes[1].hist(unique_rows, bins=20, color="#4C78A8", edgecolor="white")
        axes[1].axvline(n_train, color="red", ls="--", label=f"Seluruh data latih ({n_train})")
        axes[1].axvline(np.mean(unique_rows), color="black", ls=":",
                        label=f"Rata-rata {np.mean(unique_rows):.0f} "
                              f"({np.mean(unique_rows) / n_train:.0%})")
        axes[1].legend(fontsize=8)
    except AttributeError:
        axes[1].text(0.5, 0.5, "estimators_samples_ tidak tersedia\ndi versi scikit-learn ini",
                     ha="center", va="center")
    axes[1].set_title("Bootstrap: tiap pohon hanya melihat\n~63% baris data yang unik")
    axes[1].set_xlabel("Baris unik yang dipakai satu pohon")
    axes[1].set_ylabel("Jumlah pohon")

    # (c) kedalaman pohon
    depths = [t.get_depth() for t in trees]
    vals, cnts = np.unique(depths, return_counts=True)
    axes[2].bar(vals, cnts, color="#72B7B2")
    axes[2].set_title(f"Kedalaman tiap pohon\n(rata-rata node: "
                      f"{np.mean([t.tree_.node_count for t in trees]):.0f})")
    axes[2].set_xlabel("Kedalaman")
    axes[2].set_ylabel("Jumlah pohon")

    fig.suptitle("Kenapa pohon-pohonnya tidak sama? Data acak (bootstrap) + fitur acak "
                 "di tiap percabangan", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig, "5_keragaman_hutan.png"


# --------------------------------------------------------------------------- #
# 6. Batas keputusan 2D: 1 pohon vs banyak pohon
# --------------------------------------------------------------------------- #
def fig_boundary_2d(X, y, classes, test_size):
    """Proyeksikan 63 fitur ke 2D (PCA) agar batas keputusan bisa digambar."""
    Z = PCA(n_components=2, random_state=42).fit_transform(X)
    code = {c: i for i, c in enumerate(classes)}
    yc = np.array([code[v] for v in y])
    Z_tr, Z_te, y_tr, y_te = train_test_split(
        Z, yc, test_size=test_size, random_state=42, stratify=yc)

    pad = 0.5
    xx, yy = np.meshgrid(
        np.linspace(Z[:, 0].min() - pad, Z[:, 0].max() + pad, 250),
        np.linspace(Z[:, 1].min() - pad, Z[:, 1].max() + pad, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]

    models = [
        ("1 pohon", DecisionTreeClassifier(random_state=42)),
        ("10 pohon", RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=-1)),
        ("200 pohon", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ]
    palette = [CLASS_COLORS.get(c, "#999") for c in classes]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(palette)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
    for ax, (name, m) in zip(axes, models):
        m.fit(Z_tr, y_tr)
        zz = m.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=np.arange(len(classes) + 1) - 0.5,
                    cmap=cmap, alpha=0.25)
        ax.scatter(Z_te[:, 0], Z_te[:, 1], c=y_te, cmap=cmap, s=14,
                   edgecolor="k", linewidth=0.3)
        ax.set_title(f"{name}  |  akurasi uji 2D: {m.score(Z_te, y_te):.1%}")
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
    handles = [plt.Line2D([], [], marker="o", ls="", color=palette[i], label=c)
               for i, c in enumerate(classes)]
    axes[2].legend(handles=handles, loc="best", fontsize=9)
    fig.suptitle("Batas keputusan: 1 pohon cenderung bergerigi/kaku, banyak pohon lebih halus\n"
                 "(63 fitur diringkas jadi 2 sumbu PCA hanya untuk ilustrasi, "
                 "jadi akurasinya lebih rendah dari model asli)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig, "6_batas_keputusan_2d.png"


def main():
    args = parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    X, y = load_data(args.dataset)
    try:
        model = joblib.load(args.model)
    except FileNotFoundError:
        raise SystemExit(f"Model tidak ditemukan di '{args.model}'. Jalankan train_model.py dulu.")
    if not hasattr(model, "estimators_"):
        raise SystemExit("Model bukan RandomForest, tidak ada pohon yang bisa digambar.")
    if not 0 <= args.tree < len(model.estimators_):
        raise SystemExit(f"--tree harus antara 0 dan {len(model.estimators_) - 1}.")

    classes = [str(c) for c in model.classes_]
    X_train, X_test, _, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y)
    samples = pick_samples(X_test, y_test, classes, args.seed)
    path_label = "next_track" if "next_track" in samples else classes[0]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    figures = [
        fig_single_tree(model, classes, args.tree, args.max_depth),
        fig_tree_grid(model, classes),
        fig_decision_path(model, classes, args.tree, path_label, samples[path_label]),
        fig_voting(model, classes, samples),
        fig_diversity(model, len(X_train)),
        fig_boundary_2d(X, y, classes, args.test_size),
    ]
    for fig, name in figures:
        path = out_dir / name
        fig.savefig(path, dpi=130)
        print(f"Tersimpan: {path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
