"""
Generate Publication-Quality Comparison Figures: ResNet50 vs ViT-B/16
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

res_df = pd.read_csv("branch_a/results/imagenet_ai_0419_biggan/test_predictions.csv")
vit_df = pd.read_csv("results/vit/imagenet_ai_0419_biggan/test_predictions.csv")

y_true = res_df["label"].values.astype(int)
res_prob = res_df["probability_ai"].values
vit_prob = vit_df["probability_ai"].values

res_pred = (res_prob >= 0.5).astype(int)
vit_pred = (vit_prob >= 0.5).astype(int)

fpr_res, tpr_res, _ = roc_curve(y_true, res_prob)
fpr_vit, tpr_vit, _ = roc_curve(y_true, vit_prob)
auc_res = roc_auc_score(y_true, res_prob)
auc_vit = roc_auc_score(y_true, vit_prob)

prec_res, rec_res, _ = precision_recall_curve(y_true, res_prob)
prec_vit, rec_vit, _ = precision_recall_curve(y_true, vit_prob)
pr_res = average_precision_score(y_true, res_prob)
pr_vit = average_precision_score(y_true, vit_prob)

cm_res = confusion_matrix(y_true, res_pred)
cm_vit = confusion_matrix(y_true, vit_pred)

fig, axes = plt.subplots(2, 2, figsize=(15, 12), dpi=150)
fig.patch.set_facecolor("#0f172a")

for ax in axes.flat:
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#475569")

# 1. ROC Curve
ax = axes[0, 0]
ax.plot(fpr_res, tpr_res, label=f"ResNet50 (AUC = {auc_res:.4f})", color="#f59e0b", lw=2.5)
ax.plot(fpr_vit, tpr_vit, label=f"ViT-B/16 (AUC = {auc_vit:.4f})", color="#38bdf8", lw=2.5)
ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.5)
ax.set_title("ROC Curves: ResNet50 vs ViT-B/16 (Held-Out BigGAN)", color="#f8fafc", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("False Positive Rate", color="#cbd5e1", fontsize=11)
ax.set_ylabel("True Positive Rate", color="#cbd5e1", fontsize=11)
ax.legend(facecolor="#334155", edgecolor="#475569", labelcolor="#f8fafc", loc="lower right", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")

# 2. PR Curve
ax = axes[0, 1]
ax.plot(rec_res, prec_res, label=f"ResNet50 (PR-AUC = {pr_res:.4f})", color="#f59e0b", lw=2.5)
ax.plot(rec_vit, prec_vit, label=f"ViT-B/16 (PR-AUC = {pr_vit:.4f})", color="#38bdf8", lw=2.5)
ax.set_title("Precision-Recall Curves: ResNet50 vs ViT-B/16", color="#f8fafc", fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Recall (AI Detect Rate)", color="#cbd5e1", fontsize=11)
ax.set_ylabel("Precision", color="#cbd5e1", fontsize=11)
ax.legend(facecolor="#334155", edgecolor="#475569", labelcolor="#f8fafc", loc="lower left", fontsize=11)
ax.grid(True, linestyle="--", alpha=0.3, color="#94a3b8")


def plot_cm(ax, cm, title, cmap_color):
    ax.matshow(cm, cmap=cmap_color, alpha=0.85)
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = val / np.sum(cm[i]) * 100
            txt_color = "#000000" if val > 1500 else "#ffffff"
            ax.text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center",
                    color=txt_color, fontsize=14, fontweight="bold")
    ax.set_title(title, color="#f8fafc", fontsize=13, fontweight="bold", pad=18)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Real", "Pred AI"], color="#cbd5e1", fontsize=11)
    ax.set_yticklabels(["Actual Real", "Actual AI"], color="#cbd5e1", fontsize=11)
    ax.grid(False)


# 3. ResNet50 CM
plot_cm(axes[1, 0], cm_res, "ResNet50 Confusion Matrix (N=5,000)", plt.cm.Oranges)

# 4. ViT-B/16 CM
plot_cm(axes[1, 1], cm_vit, "ViT-B/16 Confusion Matrix (N=5,000)", plt.cm.Blues)

plt.tight_layout(pad=3.0)
out_path = Path("results/vit/resnet50_vs_vit_benchmark.png")
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor="none")
plt.close()

print("Saved benchmark figure to:", out_path)
