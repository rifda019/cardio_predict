"""Grafik Matplotlib/Seaborn dengan gaya seragam. Setiap fungsi mengembalikan Figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from core import CLASS, TARGET
from ui import BLUE, NAVY, PINK, RED, SKY

CLASS_COLORS = [BLUE, RED]  # kelas 0 = biru, kelas 1 = merah
CMAP = LinearSegmentedColormap.from_list("cardio", [BLUE, "#FFFFFF", RED])
CMAP_SEQ = LinearSegmentedColormap.from_list("cardio_seq", ["#FFFFFF", SKY, NAVY])
GRAY = "#64748B"


def new_fig(size=(7, 4.2), ncols=1):
    sns.set_theme(style="whitegrid", rc={
        "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlesize": 12.5, "axes.titlepad": 14,
        "axes.edgecolor": "#CBD5E1", "grid.color": "#EAF0FA", "text.color": "#1E293B",
        "axes.labelcolor": "#334155", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False})
    return plt.subplots(1, ncols, figsize=size, dpi=150)


def hist_by_class(df, col, title, xlabel, bins=35):
    fig, ax = new_fig()
    data = df[[col, TARGET]].dropna()
    edges = np.histogram_bin_edges(data[col], bins=bins)
    for k in (0, 1):
        ax.hist(data.loc[data[TARGET] == k, col], bins=edges, alpha=.55, color=CLASS_COLORS[k], label=CLASS[k])
    ax.set(title=title, xlabel=xlabel, ylabel="Jumlah data")
    ax.legend()
    return fig


def count_by_class(df, col, mapping, title, xlabel):
    fig, ax = new_fig()
    table = pd.crosstab(df[col], df[TARGET]).reindex(index=list(mapping), columns=[0, 1], fill_value=0)
    table.index = list(mapping.values())
    table.columns = [CLASS[0], CLASS[1]]
    table.plot.bar(ax=ax, color=CLASS_COLORS, rot=0, width=.75)
    for bars in ax.containers:
        ax.bar_label(bars, fontsize=8, padding=2)
    ax.set(title=title, xlabel=xlabel, ylabel="Jumlah data")
    ax.margins(y=.22)
    ax.legend(title="Label cardio", ncol=2)
    return fig


def target_chart(df):
    fig, ax = new_fig()
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    for k in (0, 1):
        bar = ax.bar(CLASS[k], counts[k], color=CLASS_COLORS[k], label=CLASS[k], width=.6)
        ax.bar_label(bar, padding=3)
    ax.set(title="Distribusi Kelas Target", xlabel="Label cardio", ylabel="Jumlah data")
    ax.margins(y=.25)
    ax.legend(loc="upper center", ncol=2)
    return fig


def factor_summary(df):
    fig, ax = new_fig()
    factors = {"Kolesterol di atas normal/tinggi": df["cholesterol"] > 1,
               "Glukosa di atas normal/tinggi": df["gluc"] > 1, "Merokok": df["smoke"] == 1,
               "Konsumsi alkohol": df["alco"] == 1, "Tidak aktif fisik": df["active"] == 0}
    bars = ax.barh(list(factors), [m.mean() * 100 for m in factors.values()],
                   color=[RED, PINK, NAVY, BLUE, SKY])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(title="Ringkasan Faktor Kesehatan", xlabel="Persentase data (%)", ylabel="Faktor")
    ax.margins(x=.18)
    ax.invert_yaxis()
    return fig


def rate_chart(rates: pd.Series, title, xlabel):
    """Proporsi kelas 1 per kelompok."""
    fig, ax = new_fig()
    bars = ax.bar([str(i) for i in rates.index], rates.to_numpy() * 100,
                  color=sns.color_palette(CMAP(np.linspace(.0, 1, len(rates)) * .35 + .65)))
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set(title=title, xlabel=xlabel, ylabel="Proporsi kelas 1 (%)", ylim=(0, 105))
    return fig


def box_by_class(df, col, title, ylabel):
    fig, ax = new_fig()
    data = [df.loc[df[TARGET] == k, col].dropna() for k in (0, 1)]
    boxes = ax.boxplot(data, patch_artist=True, widths=.5, showfliers=False,
                       medianprops={"color": "white", "linewidth": 2})
    for patch, color in zip(boxes["boxes"], CLASS_COLORS):
        patch.set(facecolor=color, edgecolor=color, label=CLASS[len(ax.get_legend_handles_labels()[0]) % 2])
    ax.set_xticks([1, 2], [CLASS[0], CLASS[1]])
    ax.set(title=title, xlabel="Label cardio", ylabel=ylabel)
    ax.margins(y=.2)
    ax.legend(ncol=2, loc="upper center")
    return fig


def before_after(before, after, col):
    fig, axes = new_fig((9, 3.8), ncols=2)
    for ax, data, title, color in [(axes[0], before, "Sebelum", RED), (axes[1], after, "Sesudah", BLUE)]:
        ax.boxplot(data[col].dropna(), patch_artist=True, widths=.45,
                   boxprops={"facecolor": color, "alpha": .7}, medianprops={"color": NAVY},
                   flierprops={"marker": "o", "markersize": 3, "markeredgecolor": color})
        ax.set_xticks([1], [col])
        ax.set(title=f"{title} pembersihan: {col}", ylabel="Nilai")
    return fig


def correlation(corr):
    fig, ax = new_fig((10, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=CMAP, vmin=-1, vmax=1, center=0, linewidths=.8,
                annot_kws={"size": 8}, cbar_kws={"label": "Koefisien korelasi Pearson"}, ax=ax)
    ax.set(title="Correlation Heatmap", xlabel="Variabel", ylabel="Variabel")
    return fig


def confusion(cm):
    fig, ax = new_fig((6.4, 4.8))
    tn, fp, fn, tp = cm.ravel()
    labels = np.array([[f"True Negative\n{tn}", f"False Positive\n{fp}"],
                       [f"False Negative\n{fn}", f"True Positive\n{tp}"]])
    sns.heatmap(cm, annot=labels, fmt="", cmap=CMAP_SEQ, vmin=0, linewidths=4, xticklabels=["Kelas 0", "Kelas 1"],
                yticklabels=["Kelas 0", "Kelas 1"], cbar_kws={"label": "Jumlah data"}, ax=ax)
    ax.set(title="Confusion Matrix", xlabel="Label prediksi", ylabel="Label aktual")
    return fig


def metric_bars(names, values, baseline):
    fig, ax = new_fig((6.4, 4.8))
    bars = ax.bar(names, [v * 100 for v in values], color=[NAVY, BLUE, RED, PINK])
    ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax.axhline(baseline * 100, ls="--", color=GRAY, label=f"Accuracy tebakan kelas mayoritas ({baseline:.1%})")
    ax.set(title="Perbandingan Metrik Evaluasi", xlabel="Metrik", ylabel="Nilai (%)", ylim=(0, 112))
    ax.legend(loc="upper right", fontsize=8)
    return fig


def curve(x, y, title, xlabel, ylabel, label, reference=None, reference_label="", marker=None):
    fig, ax = new_fig((6.2, 4.8))
    ax.plot(x, y, color=RED, lw=2.4, label=label, marker=marker)
    if reference is not None:
        ax.plot(reference[0], reference[1], ls="--", color=BLUE, label=reference_label)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(-.01, 1.01), ylim=(0, 1.05))
    ax.legend(loc="lower right" if y[-1] >= y[0] else "lower left", fontsize=9)
    return fig


def probability_hist(proba, y):
    fig, ax = new_fig((9, 4))
    for k in (0, 1):
        ax.hist(proba[y == k], bins=np.linspace(0, 1, 31), alpha=.55, color=CLASS_COLORS[k],
                label=f"Label aktual {CLASS[k]}")
    ax.axvline(.5, color=NAVY, ls="--", label="Batas keputusan 0,5")
    ax.set(title="Sebaran Estimasi Probabilitas Kelas 1 (data testing)",
           xlabel="Estimasi probabilitas kelas 1", ylabel="Jumlah data")
    ax.legend(fontsize=9)
    return fig


def horizontal(names, values, errors, title, xlabel, ylabel):
    fig, ax = new_fig((8.5, 4.8))
    colors = [RED if i < 3 else BLUE for i in range(len(names))]
    ax.barh(names, values, xerr=errors, color=colors, error_kw={"ecolor": GRAY, "capsize": 3})
    ax.invert_yaxis()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return fig


def grouped(table: pd.DataFrame, title, xlabel, ylabel):
    fig, ax = new_fig((10, 4.8))
    (table * 100).plot.bar(ax=ax, color=[NAVY, BLUE, RED, PINK, SKY][:table.shape[1]], rot=0, width=.82)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, ylim=(0, 105))
    ax.legend(ncol=table.shape[1], loc="upper center", fontsize=8.5)
    return fig


def grid_heatmap(table):
    fig, ax = new_fig((7, 4.2))
    sns.heatmap(table * 100, annot=True, fmt=".2f", cmap=CMAP_SEQ, linewidths=3,
                cbar_kws={"label": "Accuracy CV (%)"}, ax=ax)
    ax.set(title="Accuracy menurut C dan gamma", xlabel="gamma", ylabel="C")
    return fig


def smote_counts(before: dict, after: dict):
    """Jumlah data per kelas pada data training, sebelum dan sesudah SMOTE."""
    fig, ax = new_fig((7, 4.2))
    x, width = np.arange(2), .36
    for offset, (name, data, color) in zip((-width / 2, width / 2), [("Sebelum SMOTE", before, SKY),
                                                                      ("Sesudah SMOTE", after, NAVY)]):
        bars = ax.bar(x + offset, [data[0], data[1]], width, label=name, color=color)
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xticks(x, [CLASS[0], CLASS[1]])
    ax.set(title="Distribusi Kelas pada Data Training", xlabel="Label cardio", ylabel="Jumlah data")
    ax.margins(y=.2)
    ax.legend(ncol=2, loc="upper center")
    return fig


def ig_chart(table: pd.DataFrame):
    """Information gain tiap fitur; fitur terpilih berwarna merah."""
    from matplotlib.patches import Patch
    fig, ax = new_fig((8, 4.6))
    colors = [RED if s else "#B6C4DD" for s in table["Terpilih"]]
    bars = ax.barh(table["Fitur"], table["Information gain (bit)"], color=colors)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8.5)
    ax.invert_yaxis()
    ax.margins(x=.15)
    ax.set(title="Information Gain per Fitur (data training setelah SMOTE)", xlabel="Information gain (bit)",
           ylabel="Fitur")
    ax.legend(handles=[Patch(color=RED, label="Terpilih"), Patch(color="#B6C4DD", label="Tidak terpilih")],
              loc="lower right")
    return fig


def k_curve_chart(values: dict, chosen: int):
    """Accuracy cross validation menurut jumlah fitur terpilih."""
    fig, ax = new_fig((7, 4.2))
    ks = sorted(int(k) for k in values)
    mean = np.array([values[str(k)][0] for k in ks]) * 100
    std = np.array([values[str(k)][1] for k in ks]) * 100
    ax.errorbar(ks, mean, yerr=std, color=BLUE, marker="o", capsize=3, label="Accuracy CV (±1 simpangan baku)")
    ax.axvline(chosen, color=RED, ls="--", label=f"Dipilih: {chosen} fitur")
    ax.set_xticks(ks)
    ax.set(title="Pemilihan Jumlah Fitur (data training)", xlabel="Jumlah fitur terpilih", ylabel="Accuracy (%)")
    ax.legend(loc="lower right")
    return fig
