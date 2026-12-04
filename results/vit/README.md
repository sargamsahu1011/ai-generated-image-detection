# Vision Transformer (ViT-B/16) AI Image Detector

This directory stores the training, validation, and held-out test artifacts for the **Vision Transformer (`vit_b_16`)** experiment, benchmarked against the Branch A (`ResNet50`) baseline under the Leave-One-Generator-Out (LOGO) protocol.

---

## 1. Architecture & Training Setup

* **Backbone**: `torchvision.models.vit_b_16` (`ViT_B_16_Weights.DEFAULT`, ImageNet-1K pretrained, 86,567,656 parameters)
* **Classification Head**: `Dropout(p=0.3) -> Linear(768, 1)`
* **Optimization**: `AdamW` ($\text{lr}=5\times 10^{-5}$, `weight_decay=1e-4`), Cosine Annealing LR scheduler ($\eta_{\min}=10^{-6}$), gradient clipping ($\le 1.0$), FP16 AMP on CUDA (`NVIDIA GeForce RTX 4050 Laptop GPU`)
* **LOGO Split (`imagenet_ai_0419_biggan` held out)**:
  * **Train**: 23,999 images (`vqdm`, `sdv5`, `wukong`, `adm`, `glide`, `midjourney`)
  * **Validation**: 6,000 images (3,000 Real / 3,000 AI across the 6 seen generators)
  * **Held-Out Test**: 5,000 images (2,500 Real / 2,500 AI from `imagenet_ai_0419_biggan`)

---

## 2. Benchmark Results Summary

| Split | Accuracy | Macro F1 | ROC-AUC | Real Prec / Rec | Fake Prec / Rec |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Validation (Seen Generators, Best Epoch 3)** | 89.80% | 0.8979 | 0.9633 | 91.92% / 87.27% | 87.88% / 92.33% |
| **Held-Out BigGAN Test (Unseen OOD)** | **89.06%** | **0.8906** | **0.9624** | 89.49% / 88.52% | 88.64% / **89.60%** |

Compared to the ResNet50 baseline on the held-out `BigGAN` test set (`85.08%` accuracy, `0.9576` ROC-AUC, `75.08%` AI recall), `ViT-B/16` improves unseen accuracy by **+3.98%** and reduces missed AI images from **623** to **260** (-58.3%).

---

## 3. Usage

```bash
# Train, validate, and test ViT-B/16 on the BigGAN LOGO split
python vit_detector.py --held-out imagenet_ai_0419_biggan --epochs 5 --batch-size 32 --workers 0

# Regenerate the ResNet50 vs. ViT-B/16 comparison plot (requires test_predictions.csv)
python generate_comparison_chart.py
```

---

## 4. Files in This Directory

* [`VIT_VS_RESNET50_BENCHMARK.md`](VIT_VS_RESNET50_BENCHMARK.md) — Detailed benchmark report and confusion matrices
* [`resnet50_vs_vit_benchmark.png`](resnet50_vs_vit_benchmark.png) — ROC curve, PR curve, and confusion matrix comparison
* [`imagenet_ai_0419_biggan/vit_metrics_summary.json`](imagenet_ai_0419_biggan/vit_metrics_summary.json) — Validation & test metrics JSON
* [`imagenet_ai_0419_biggan/training_history.json`](imagenet_ai_0419_biggan/training_history.json) — Per-epoch loss, accuracy, F1, ROC-AUC, and LR logs
* [`imagenet_ai_0419_biggan/training_progression.png`](imagenet_ai_0419_biggan/training_progression.png) — Loss and accuracy curves across 5 epochs
