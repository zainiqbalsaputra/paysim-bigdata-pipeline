import csv
import json
import math
import os
import pathlib
import re
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

JSON_PATH = pathlib.Path("report/ml_ekt02_analysis.json")
CSV_PATH = pathlib.Path("report/ml_pca_sample.csv")
CLS_PATH = pathlib.Path("report/ml_classification_report.txt")
OUT_DIR = pathlib.Path("report/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.2,
    "savefig.facecolor": "white",
})


def save_fig(fig, filename):
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    raw = out_path.read_bytes()
    w, h = struct.unpack(">II", raw[16:24])
    print(f"SAVED: {out_path} | bytes={len(raw):,} | px={w}x{h}")


def parse_classification_report(path):
    text = path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n")

    def extract_model(header_name):
        pat = re.compile(
            rf"=== EVALUATION: {re.escape(header_name)} ===\n"
            r"ROC-AUC\s*:\s*([0-9.]+)\n"
            r"PR-AUC\s*:\s*([0-9.]+)\n"
            r"Fraud Precision \(1\)\s*:\s*([0-9.]+)\n"
            r"Fraud Recall \(1\)\s*:\s*([0-9.]+)\n"
            r"Fraud F1-Score \(1\)\s*:\s*([0-9.]+)\n"
            r"Weighted F1-Score\s*:\s*([0-9.]+)\n"
            r"Confusion Matrix\s*:\s*TP=(\d+),\s*FP=(\d+),\s*FN=(\d+),\s*TN=(\d+)"
        )
        m = pat.search(text)
        if not m:
            raise ValueError(f"Failed to parse evaluation block for '{header_name}'")
        return {
            "roc_auc": float(m.group(1)),
            "pr_auc": float(m.group(2)),
            "precision": float(m.group(3)),
            "recall": float(m.group(4)),
            "f1_fraud": float(m.group(5)),
            "f1_weighted": float(m.group(6)),
            "tp": int(m.group(7)),
            "fp": int(m.group(8)),
            "fn": int(m.group(9)),
            "tn": int(m.group(10)),
        }

    lr = extract_model("Logistic Regression (Tuned)")
    rf = extract_model("Random Forest (Tuned)")

    fi_block = re.search(
        r"=== TOP 10 FEATURE IMPORTANCES \(RANDOM FOREST\) ===\n((?:[^\n:]+\s*:\s*[0-9.]+\n?)+)",
        text,
    )
    if not fi_block:
        raise ValueError("Failed to parse Top 10 Feature Importances block")
    fi_items = []
    for line in fi_block.group(1).strip().splitlines():
        name, val = line.split(":")
        fi_items.append((name.strip(), float(val.strip())))
    if len(fi_items) != 10:
        raise ValueError(f"Expected 10 feature importances, got {len(fi_items)}")
    return lr, rf, fi_items


data = json.loads(JSON_PATH.read_bytes().decode("utf-8-sig"))
lr_m, rf_m, fi_items = parse_classification_report(CLS_PATH)

with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
    csv_rows = list(csv.DictReader(f))
pc1 = np.array([float(r["pc1"]) for r in csv_rows], dtype=float)
pc2 = np.array([float(r["pc2"]) for r in csv_rows], dtype=float)
clusters = np.array([int(r["cluster"]) for r in csv_rows], dtype=int)
frauds = np.array([int(r["isFraud"]) for r in csv_rows], dtype=int)

short_labels = {
    "amount": "amount",
    "oldbalanceOrg": "oldBalOrg",
    "newbalanceOrig": "newBalOrig",
    "oldbalanceDest": "oldBalDest",
    "newbalanceDest": "newBalDest",
    "errorBalanceOrig": "errBalOrig",
    "errorBalanceDest": "errBalDest",
    "amountToOldBalOrigRatio": "amt/oldBalOrg",
    "isAccountDrained": "isDrained",
    "isDestMerchant": "isMerchant",
    "hourOfDay": "hourOfDay",
    "dayOfMonth": "dayIdx(0-30)",
    "label": "isFraud",
}

# ---------------------------------------------------------
# FIG 01: 13x13 Pearson Correlation Heatmap
# ---------------------------------------------------------
corr_cols = data["corr_cols"]
corr_mat = np.array(data["pearson_matrix_13x13"], dtype=float)
disp_cols = [short_labels.get(c, c) for c in corr_cols]

fig, ax = plt.subplots(figsize=(10.6, 8.8))
ax.grid(False)
im = ax.imshow(corr_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(disp_cols)))
ax.set_yticks(range(len(disp_cols)))
ax.set_xticklabels(disp_cols, rotation=38, ha="right")
ax.set_yticklabels(disp_cols)

for i in range(len(disp_cols)):
    for j in range(len(disp_cols)):
        val = corr_mat[i, j]
        txt_col = "white" if abs(val) >= 0.55 else "#0F172A"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, color=txt_col)
        if i != j and abs(val) >= 0.90:
            rect = patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#111827", linewidth=1.6)
            ax.add_patch(rect)

cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
cbar.set_label("Pearson Correlation (r)")
ax.set_title("Matriks Korelasi Pearson (12 Fitur Numerik + isFraud, n = 6.362.620)", pad=12)
fig.text(
    0.5, -0.02,
    "Kotak tebal menandai multikolinearitas ekstrem (|r| >= 0.90): oldBalOrg-newBalOrig (+0.999), "
    "oldBalDest-newBalDest (+0.977), amount-errBalOrig (-0.971). dayIdx = floor(step / 24).",
    ha="center", fontsize=8.0, color="#475569",
)
save_fig(fig, "fig01_pearson_correlation_heatmap.png")

# ---------------------------------------------------------
# FIG 02: Transaction Type Contingency & Chi-Square Test
# ---------------------------------------------------------
t_rows = data["type_contingency"]
t_names = [r["type"] for r in t_rows]
t_total_m = [r["total_tx"] / 1e6 for r in t_rows]
t_fraud = [r["fraud_tx"] for r in t_rows]
t_rate = [r["fraud_rate_pct"] for r in t_rows]
chi = data["chi_square_type_vs_label"]
p_label = "p < 0.001 (float64 underflow = 0.0)" if chi["pValue_underflow_zero"] else f"p = {chi['pValue']:.3e}"

fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
x = np.arange(len(t_names))

b0 = axes[0].bar(x, t_total_m, color="#334155", width=0.62)
axes[0].set_title("Volume Transaksi per Tipe")
axes[0].set_ylabel("Total Transaksi (Juta)")
axes[0].set_xticks(x)
axes[0].set_xticklabels(t_names, rotation=20, ha="right")
axes[0].set_ylim(0, max(t_total_m) * 1.18)
axes[0].grid(axis="x", visible=False)
for rect, raw_n in zip(b0, [r["total_tx"] for r in t_rows]):
    axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.04, f"{raw_n:,}", ha="center", va="bottom", fontsize=7.6)

f_colors = ["#DC2626" if v > 0 else "#CBD5E1" for v in t_fraud]
b1 = axes[1].bar(x, t_fraud, color=f_colors, width=0.62)
axes[1].set_title("Jumlah Kasus Fraud per Tipe")
axes[1].set_ylabel("Jumlah Transaksi Fraud")
axes[1].set_xticks(x)
axes[1].set_xticklabels(t_names, rotation=20, ha="right")
axes[1].set_ylim(0, max(t_fraud) * 1.20)
axes[1].grid(axis="x", visible=False)
for rect, fv in zip(b1, t_fraud):
    axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 90, f"{fv:,}", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if fv > 0 else "normal")

r_colors = ["#B91C1C" if v > 0 else "#CBD5E1" for v in t_rate]
b2 = axes[2].bar(x, t_rate, color=r_colors, width=0.62)
axes[2].set_title("Fraud Rate (%) per Tipe")
axes[2].set_ylabel("Fraud Rate (%)")
axes[2].set_xticks(x)
axes[2].set_xticklabels(t_names, rotation=20, ha="right")
axes[2].set_ylim(0, max(t_rate) * 1.24)
axes[2].grid(axis="x", visible=False)
for rect, rv in zip(b2, t_rate):
    axes[2].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.018, f"{rv:.4f}%", ha="center", va="bottom", fontsize=7.5)

fig.suptitle(
    f"Distribusi Fraud Berdasarkan Tipe Transaksi — Uji Chi-Square: chi2 = {chi['statistic']:,.2f}, df = {chi['degreesOfFreedom']}, {p_label}",
    fontsize=11.0, fontweight="bold", y=1.03,
)
fig.text(
    0.5, -0.02,
    "100% dari 8.213 transaksi fraud terkonsentrasi hanya pada TRANSFER (4.097) dan CASH_OUT (4.116). PAYMENT, CASH_IN, dan DEBIT memiliki 0 fraud.",
    ha="center", fontsize=8.1, color="#475569",
)
fig.subplots_adjust(wspace=0.28)
save_fig(fig, "fig02_type_fraud_and_chisquare.png")

# ---------------------------------------------------------
# FIG 03: PCA Scree Plot & Factor Loadings (12x5)
# ---------------------------------------------------------
ev = np.array(data["pca_explained_variance"], dtype=float) * 100.0
cum_ev = np.cumsum(ev)
pc_labels = [f"PC{i+1}" for i in range(len(ev))]
num_cols = data["numeric_cols"]
loadings_mat = np.array([data["pca_loadings"][c] for c in num_cols], dtype=float)
load_row_labels = [short_labels.get(c, c) for c in num_cols]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.0, 1.15]})

xp = np.arange(len(ev))
bars = ax1.bar(xp, ev, color="#0284C7", width=0.58, label="Variansi per PC (%)")
ax1.plot(xp, cum_ev, color="#DC2626", marker="o", linewidth=2.0, markersize=6, label="Kumulatif (%)")
ax1.axhline(76.52, color="#94A3B8", linestyle=":", linewidth=1.0)
ax1.set_xticks(xp)
ax1.set_xticklabels(pc_labels)
ax1.set_ylabel("Explained Variance (%)")
ax1.set_ylim(0, 92)
ax1.set_title("PCA Scree & Variansi Kumulatif (k = 5)")
ax1.grid(axis="x", visible=False)
for idx_b, (rect, v) in enumerate(zip(bars, ev)):
    if idx_b == 0:
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() - 2.2, f"{v:.2f}%", ha="center", va="top", fontsize=7.8, color="white", fontweight="bold")
    else:
        ax1.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.0, color="#0369A1")
for xi, cv in zip(xp, cum_ev):
    ax1.text(xi, cv + 2.6, f"{cv:.2f}%", ha="center", va="bottom", fontsize=7.8, color="#B91C1C", fontweight="bold")
ax1.legend(loc="center right")

ax2.grid(False)
im_l = ax2.imshow(loadings_mat, cmap="RdBu_r", vmin=-0.82, vmax=0.82, aspect="auto")
ax2.set_xticks(range(len(pc_labels)))
ax2.set_xticklabels(pc_labels)
ax2.set_yticks(range(len(load_row_labels)))
ax2.set_yticklabels(load_row_labels)
ax2.set_title("Bobot PCA Loadings (12 Fitur x 5 PC)")
for i in range(loadings_mat.shape[0]):
    for j in range(loadings_mat.shape[1]):
        lv = loadings_mat[i, j]
        tc = "white" if abs(lv) >= 0.45 else "#0F172A"
        ax2.text(j, i, f"{lv:+.2f}", ha="center", va="center", fontsize=7.6, color=tc)
cb2 = fig.colorbar(im_l, ax=ax2, fraction=0.046, pad=0.03)
cb2.set_label("Loading Weight")

fig.suptitle("Analisis Komponen Utama (PCA k = 5) pada StandardScaler(withMean=True, withStd=True)", fontsize=11.0, fontweight="bold", y=1.02)
fig.subplots_adjust(wspace=0.34)
save_fig(fig, "fig03_pca_scree_and_loadings.png")

# ---------------------------------------------------------
# FIG 04: K-Means Selection Loop (Elbow WSSSE & Silhouette)
# ---------------------------------------------------------
km_sel = data["kmeans_selection"]
ks = np.array([r["k"] for r in km_sel], dtype=int)
wssse_m = np.array([r["wssse"] / 1e6 for r in km_sel], dtype=float)
sils = np.array([r["silhouette"] for r in km_sel], dtype=float)
iters = [r["iterations"] for r in km_sel]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))

ax1.plot(ks, wssse_m, color="#1D4ED8", marker="o", linewidth=2.2, markersize=7)
ax1.scatter([4], [wssse_m[ks == 4][0]], s=150, color="#F59E0B", edgecolor="#1E3A8A", linewidth=1.6, zorder=5, label="Model terpilih (k = 4)")
ax1.set_xticks(ks)
ax1.set_xlabel("Jumlah Cluster (k)")
ax1.set_ylabel("WSSSE / Training Cost (Juta)")
ax1.set_title("Kurva Elbow: WSSSE per k")
ax1.set_ylim(20, 54)
for idx in range(len(ks)):
    ax1.text(ks[idx], wssse_m[idx] + 1.3, f"{wssse_m[idx]:.2f}M", ha="center", va="bottom", fontsize=7.9, color="#1E3A8A")
    if idx > 0:
        pct_drop = (wssse_m[idx] - wssse_m[idx - 1]) / wssse_m[idx - 1] * 100.0
        mx = (ks[idx - 1] + ks[idx]) / 2.0
        my = (wssse_m[idx - 1] + wssse_m[idx]) / 2.0
        ax1.text(mx, my - 1.9, f"{pct_drop:.1f}%", ha="center", va="top", fontsize=7.4, color="#B45309" if ks[idx] == 4 else "#64748B", fontweight="bold" if ks[idx] == 4 else "normal")
ax1.legend(loc="upper right")

ax2.plot(ks, sils, color="#0F766E", marker="s", linewidth=2.2, markersize=7)
ax2.scatter([4], [sils[ks == 4][0]], s=150, color="#F59E0B", edgecolor="#0F766E", linewidth=1.6, zorder=5, label="Model terpilih (k = 4)")
ax2.set_xticks(ks)
ax2.set_xlabel("Jumlah Cluster (k)")
ax2.set_ylabel("Silhouette Score (squaredEuclidean)")
ax2.set_title("Silhouette Score per k")
ax2.set_ylim(0.35, 1.09)
for k_val, sv in zip(ks, sils):
    offset = 0.025 if k_val != 5 else -0.055
    va = "bottom" if offset > 0 else "top"
    ax2.text(k_val, sv + offset, f"{sv:.4f}", ha="center", va=va, fontsize=8.0, color="#0F766E", fontweight="bold" if k_val == 4 else "normal")
ax2.annotate(
    "Turun tajam -0.3086\n(k = 4 -> 5)",
    xy=(4.5, (sils[ks == 4][0] + sils[ks == 5][0]) / 2),
    xytext=(4.7, 0.80),
    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.1),
    fontsize=7.8, color="#B91C1C", ha="center",
)
ax2.legend(loc="lower left")

fig.suptitle("Evaluasi Pemilihan k K-Means pada Ruang PCA (k = 5, seed = 42, n = 6.362.620)", fontsize=11.0, fontweight="bold", y=1.02)
fig.text(
    0.5, -0.02,
    f"Keterbatasan metodologis: seluruh k = 2..6 mencapai batas default maxIter = 20 (iterasi tercatat: {iters}), sehingga konvergensi penuh belum diuji pada maxIter lebih tinggi.",
    ha="center", fontsize=8.0, color="#475569",
)
fig.subplots_adjust(wspace=0.25)
save_fig(fig, "fig04_kmeans_elbow_silhouette.png")

# ---------------------------------------------------------
# FIG 05: PCA 2D Scatter (2x2: Full & Zoom for Clusters & Fraud)
# ---------------------------------------------------------
z_x0, z_x1 = -12.0, 1.5
z_y0, z_y1 = -12.0, 3.0
in_zoom = (pc1 >= z_x0) & (pc1 <= z_x1) & (pc2 >= z_y0) & (pc2 <= z_y1)
n_out_all = int(np.sum(~in_zoom))
n_out_fraud = int(np.sum((~in_zoom) & (frauds == 1)))

cl_colors = {0: "#64748B", 2: "#0284C7", 3: "#D97706", 1: "#7C3AED"}
cl_sizes = {0: 6, 2: 10, 3: 11, 1: 48}
cl_alpha = {0: 0.25, 2: 0.45, 3: 0.50, 1: 0.95}
cl_draw_order = [0, 2, 3, 1]
cl_totals_map = {r["cluster"]: r["total_tx"] for r in data["cluster_totals"]}

fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.2))

# Panel (0,0): Full range by cluster
ax = axes[0, 0]
for cid in cl_draw_order:
    m = clusters == cid
    kw = dict(s=cl_sizes[cid], color=cl_colors[cid], alpha=cl_alpha[cid], rasterized=True)
    if cid == 1:
        kw["edgecolor"] = "white"
        kw["linewidth"] = 0.7
    ax.scatter(pc1[m], pc2[m], label=f"C{cid} (sampel={int(m.sum()):,}; total={cl_totals_map[cid]:,})", **kw)
rect_z = patches.Rectangle((z_x0, z_y0), z_x1 - z_x0, z_y1 - z_y0, fill=False, edgecolor="#DC2626", linestyle="--", linewidth=1.3, label="Area zoom")
ax.add_patch(rect_z)
ax.set_xlim(-144, 6)
ax.set_ylim(-30, 46)
ax.set_xlabel("PC1 (29.01%)")
ax.set_ylabel("PC2 (18.09%)")
ax.set_title("Cluster K-Means (k = 4) — Rentang Penuh")
ax.legend(loc="lower left", fontsize=7.4, markerscale=1.0)

# Panel (0,1): Zoomed core by cluster
ax = axes[0, 1]
for cid in cl_draw_order:
    m = (clusters == cid) & in_zoom
    if m.sum() == 0:
        continue
    kw = dict(s=cl_sizes[cid] + 2, color=cl_colors[cid], alpha=min(cl_alpha[cid] + 0.1, 0.95), rasterized=True)
    if cid == 1:
        kw["edgecolor"] = "white"
        kw["linewidth"] = 0.7
    ax.scatter(pc1[m], pc2[m], label=f"C{cid} (dalam zoom={int(m.sum()):,})", **kw)
ax.set_xlim(z_x0, z_x1)
ax.set_ylim(z_y0, z_y1)
ax.set_xlabel("PC1 (29.01%)")
ax.set_ylabel("PC2 (18.09%)")
ax.set_title(f"Cluster K-Means — Zoom Inti ({n_out_all} titik di luar frame)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.2, frameon=True)

# Panel (1,0): Full range Fraud vs Normal
ax = axes[1, 0]
m0 = frauds == 0
m1 = frauds == 1
ax.scatter(pc1[m0], pc2[m0], s=5, color="#94A3B8", alpha=0.22, label=f"Normal (sampel={int(m0.sum()):,})", rasterized=True)
ax.scatter(pc1[m1], pc2[m1], s=8, color="#DC2626", alpha=0.50, label=f"Fraud (semua={int(m1.sum()):,})", rasterized=True)
rect_z2 = patches.Rectangle((z_x0, z_y0), z_x1 - z_x0, z_y1 - z_y0, fill=False, edgecolor="#111827", linestyle="--", linewidth=1.3, label="Area zoom")
ax.add_patch(rect_z2)
ax.set_xlim(-144, 6)
ax.set_ylim(-30, 46)
ax.set_xlabel("PC1 (29.01%)")
ax.set_ylabel("PC2 (18.09%)")
ax.set_title("Overlay Label Fraud vs Normal — Rentang Penuh")
ax.legend(loc="lower left", fontsize=7.6)

# Panel (1,1): Zoomed core Fraud vs Normal
ax = axes[1, 1]
m0z = m0 & in_zoom
m1z = m1 & in_zoom
ax.scatter(pc1[m0z], pc2[m0z], s=6, color="#94A3B8", alpha=0.26, label=f"Normal (dalam zoom={int(m0z.sum()):,})", rasterized=True)
ax.scatter(pc1[m1z], pc2[m1z], s=9, color="#DC2626", alpha=0.50, label=f"Fraud (dalam zoom={int(m1z.sum()):,})", rasterized=True)
ax.set_xlim(z_x0, z_x1)
ax.set_ylim(z_y0, z_y1)
ax.set_xlabel("PC1 (29.01%)")
ax.set_ylabel("PC2 (18.09%)")
ax.set_title(f"Overlay Fraud vs Normal — Zoom Inti ({n_out_fraud} fraud di luar frame)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.2, frameon=True)

samp = data["sampling_metadata"]
fig.suptitle("Proyeksi 2D PCA (PC1 vs PC2 = 47.10% Variansi): Segmentasi Cluster & Sebaran Fraud", fontsize=11.4, fontweight="bold", y=1.01)
fig.text(
    0.5, -0.03,
    f"Sampel terstratifikasi tanpa limit (seed={samp['seed']}): {samp['fraud_sampled']:,} fraud (100%) + {samp['normal_sampled']:,} normal (frac={samp['normal_fraction']}). "
    "Cluster 1 terisolasi jauh di kuadran kiri-atas (ekstrem nominal); fraud bertumpuk pada inti Cluster 0, 2, dan 3.",
    ha="center", fontsize=8.0, color="#475569",
)
fig.subplots_adjust(wspace=0.20, hspace=0.50)
save_fig(fig, "fig05_pca_2d_clusters_and_fraud.png")

# ---------------------------------------------------------
# FIG 06: Cluster Profiling & Simpson's Paradox Heatmap
# ---------------------------------------------------------
ct_sorted = sorted(data["cluster_totals"], key=lambda r: r["cluster"])
c_ids = [r["cluster"] for r in ct_sorted]
fraud_total = data["fraud_total"]
c_share = [100.0 * r["fraud_tx"] / fraud_total for r in ct_sorted]
c_rate = [r["fraud_rate_pct"] for r in ct_sorted]
c_labels = [f"Cluster {r['cluster']}\n(n={r['total_tx']:,})" for r in ct_sorted]

type_order = ["TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT"]
agg_ct = {}
for row in data["cluster_profile_breakdown"]:
    key = (row["cluster"], row["type"])
    cur = agg_ct.get(key, [0, 0])
    cur[0] += row["total_tx"]
    cur[1] += row["fraud_tx"]
    agg_ct[key] = cur

rate_mat = np.full((len(c_ids), len(type_order)), np.nan, dtype=float)
text_mat = [["" for _ in type_order] for _ in c_ids]
for i, cid in enumerate(c_ids):
    for j, tp in enumerate(type_order):
        val = agg_ct.get((cid, tp))
        if val is None or val[0] == 0:
            text_mat[i][j] = "—"
        else:
            ttx, ftx = val
            rp = 100.0 * ftx / ttx
            rate_mat[i, j] = rp
            ttx_str = f"{ttx/1e6:.2f}M" if ttx >= 1e6 else (f"{ttx/1e3:.1f}k" if ttx >= 10000 else f"{ttx:,}")
            text_mat[i][j] = f"{rp:.2f}%\n({ftx:,}/{ttx_str})"

# Piecewise log-like transform for color contrast (0% -> ~0, 0.82% -> mid, 96.19% -> max)
color_mat = np.where(np.isnan(rate_mat), np.nan, np.log10(rate_mat + 0.01))
vmin_c = math.log10(0.01)
vmax_c = math.log10(100.01)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [0.95, 1.35]})

yc = np.arange(len(c_ids))
bars_c = ax1.barh(yc, c_share, color=["#64748B", "#7C3AED", "#0284C7", "#D97706"], height=0.58)
ax1.set_yticks(yc)
ax1.set_yticklabels(c_labels)
ax1.invert_yaxis()
ax1.set_xlabel("Pangsa dari Total Kasus Fraud (% dari 8.213)")
ax1.set_title("Konsentrasi Kasus Fraud & Rate Agregat")
ax1.set_xlim(0, 118)
ax1.grid(axis="y", visible=False)
for rect, sh, rt, r_obj in zip(bars_c, c_share, c_rate, ct_sorted):
    ax1.text(
        rect.get_width() + 1.5, rect.get_y() + rect.get_height() / 2,
        f"{sh:.2f}% ({r_obj['fraud_tx']:,})\nrate: {rt:.4f}%",
        va="center", ha="left", fontsize=7.8,
    )

cmap_s = matplotlib.colormaps["YlOrRd"].copy()
cmap_s.set_bad("#F1F5F9")
masked_c = np.ma.masked_invalid(color_mat)
ax2.grid(False)
im_s = ax2.imshow(masked_c, cmap=cmap_s, vmin=vmin_c, vmax=vmax_c, aspect="auto")
ax2.set_xticks(range(len(type_order)))
ax2.set_xticklabels(type_order)
ax2.set_yticks(range(len(c_ids)))
ax2.set_yticklabels([f"Cluster {cid}" for cid in c_ids])
ax2.set_title("Simpson's Paradox: Fraud Rate (%) per Cluster x Tipe")
for i in range(len(c_ids)):
    for j in range(len(type_order)):
        rv = rate_mat[i, j]
        tc = "#64748B" if np.isnan(rv) else ("white" if rv >= 5.0 else "#0F172A")
        fw = "bold" if (not np.isnan(rv) and rv >= 0.5) else "normal"
        ax2.text(j, i, text_mat[i][j], ha="center", va="center", fontsize=7.5, color=tc, fontweight=fw)

cb_s = fig.colorbar(im_s, ax=ax2, fraction=0.042, pad=0.03)
tick_rates = [0.0, 0.1, 1.0, 10.0, 96.2]
cb_s.set_ticks([math.log10(t + 0.01) for t in tick_rates])
cb_s.set_ticklabels([f"{t:g}%" for t in tick_rates])
cb_s.set_label("Fraud Rate (skala log10(rate + 0.01))")

fig.suptitle("Audit Profil Cluster K-Means (k = 4): Mengapa Agregat Cluster Menyamarkan Sub-Segmen Kritis", fontsize=11.0, fontweight="bold", y=1.02)
fig.text(
    0.5, -0.02,
    "Temuan utama: Cluster 2 tampak 'aman' secara agregat (0.1249%), padahal sub-segmen TRANSFER di dalamnya mencatat 454/472 fraud (96.19%). "
    "Di Cluster 3, 499/500 fraud berasal dari CASH_OUT (0.6134%).",
    ha="center", fontsize=8.0, color="#475569",
)
fig.subplots_adjust(wspace=0.28)
save_fig(fig, "fig06_cluster_simpson_paradox_profile.png")

# ---------------------------------------------------------
# FIG 07: Supervised Model Comparison & Confusion Matrices
# ---------------------------------------------------------
metric_names = ["ROC-AUC", "PR-AUC", "Fraud\nPrecision", "Fraud\nRecall", "Fraud\nF1"]
lr_vals = [lr_m["roc_auc"], lr_m["pr_auc"], lr_m["precision"], lr_m["recall"], lr_m["f1_fraud"]]
rf_vals = [rf_m["roc_auc"], rf_m["pr_auc"], rf_m["precision"], rf_m["recall"], rf_m["f1_fraud"]]

fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0), gridspec_kw={"width_ratios": [1.6, 1.0, 1.0]})

xm = np.arange(len(metric_names))
w = 0.38
bl = axes[0].bar(xm - w / 2, lr_vals, width=w, color="#64748B", label="Logistic Regression (Tuned)")
br = axes[0].bar(xm + w / 2, rf_vals, width=w, color="#0F766E", label="Random Forest (Tuned)")
axes[0].set_xticks(xm)
axes[0].set_xticklabels(metric_names)
axes[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[0].set_ylim(0, 1.26)
axes[0].set_ylabel("Skor Evaluasi")
axes[0].set_title("Perbandingan Metrik (Test Set = 1.272.154)")
axes[0].grid(axis="x", visible=False)
for rect, v in zip(bl, lr_vals):
    axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color="#334155")
for rect, v in zip(br, rf_vals):
    axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, color="#0F766E", fontweight="bold")
axes[0].legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, columnspacing=1.0, handletextpad=0.5)


def draw_cm(ax, m, title):
    mat_raw = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
    row_pct = mat_raw / mat_raw.sum(axis=1, keepdims=True) * 100.0
    tags = [["TN", "FP"], ["FN", "TP"]]
    ax.grid(False)
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred Normal (0)", "Pred Fraud (1)"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Aktual\nNormal (0)", "Aktual\nFraud (1)"])
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            pct = row_pct[i, j]
            raw_v = int(mat_raw[i, j])
            tc = "white" if pct >= 55 else "#0F172A"
            pct_str = f"{pct:.4f}%" if (0 < pct < 0.01 or 99.99 < pct < 100) else f"{pct:.2f}%"
            ax.text(j, i, f"{tags[i][j]} = {raw_v:,}\n({pct_str} baris)", ha="center", va="center", fontsize=8.4, color=tc, fontweight="bold")


draw_cm(axes[1], lr_m, "Confusion Matrix — LR (Tuned)")
draw_cm(axes[2], rf_m, "Confusion Matrix — RF (Tuned)")

fig.suptitle("Evaluasi Model Supervised MLlib (Class Weight, TrainValidationSplit 80/20, randomSplit 80/20 seed=42)", fontsize=10.8, fontweight="bold", y=1.03)
fig.text(
    0.5, -0.02,
    "Random Forest terbaik (numTrees=30, maxDepth=10) menekan False Positive dari 155.818 (LR) menjadi 57 (-99.96%). "
    "Catatan: bobot kelas dihitung pra-split dan split acak belum kronologis berdasarkan step.",
    ha="center", fontsize=8.0, color="#475569",
)
fig.subplots_adjust(wspace=0.40)
save_fig(fig, "fig07_supervised_model_comparison.png")

# ---------------------------------------------------------
# FIG 08: Random Forest Top 10 Feature Importances
# ---------------------------------------------------------
post_tx_set = {"errorBalanceOrig", "isAccountDrained", "newbalanceOrig", "errorBalanceDest"}
fi_names = [n for n, _ in fi_items]
fi_vals = [v * 100.0 for _, v in fi_items]
fi_colors = ["#DC2626" if n in post_tx_set else "#0284C7" for n in fi_names]
post_sum = sum(v for n, v in zip(fi_names, fi_vals) if n in post_tx_set)
pre_sum = sum(v for n, v in zip(fi_names, fi_vals) if n not in post_tx_set)

fig, ax = plt.subplots(figsize=(10.2, 5.4))
yf = np.arange(len(fi_names))
bars_f = ax.barh(yf, fi_vals, color=fi_colors, height=0.64)
ax.set_yticks(yf)
fi_labels = ["dayIdx(0-30)" if n == "dayOfMonth" else n for n in fi_names]
ax.set_yticklabels([f"{lbl}*" if orig in post_tx_set else lbl for orig, lbl in zip(fi_names, fi_labels)])
ax.invert_yaxis()
ax.set_xlabel("Feature Importance (%)")
ax.set_xlim(0, max(fi_vals) * 1.18)
ax.grid(axis="y", visible=False)
for rect, v in zip(bars_f, fi_vals):
    ax.text(rect.get_width() + 0.45, rect.get_y() + rect.get_height() / 2, f"{v:.2f}%", va="center", ha="left", fontsize=8.3, fontweight="bold")

p_post = patches.Patch(color="#DC2626", label=f"Bergantung saldo pasca-transaksi* (Top-10 sum: {post_sum:.2f}%)")
p_pre = patches.Patch(color="#0284C7", label=f"Tersedia saat/pra-transaksi (Top-10 sum: {pre_sum:.2f}%)")
ax.legend(handles=[p_post, p_pre], loc="lower right", fontsize=8.3)
ax.set_title("Top 10 Feature Importances — Random Forest (numTrees=30, maxDepth=10)", pad=10)
fig.text(
    0.5, -0.02,
    f"Total Top-10 = {post_sum + pre_sum:.2f}% (fitur lainnya = {100.0 - post_sum - pre_sum:.2f}%). "
    "Untuk blokir real-time pra-transaksi, fitur bertanda * (newbalance*) perlu direfaktor agar bebas kebocoran informasi pasca-transaksi.",
    ha="center", fontsize=8.0, color="#475569",
)
save_fig(fig, "fig08_rf_feature_importance.png")

print(f"\nALL_FIGURES_DONE | count={len(list(OUT_DIR.glob('*.png')))} | post_tx_top10={post_sum:.2f}% | pre_tx_top10={pre_sum:.2f}%")
