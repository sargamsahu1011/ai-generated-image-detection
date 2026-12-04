# Vision Transformer (ViT-B/16) vs. ResNet50 Forensics Benchmark

This report documents the training, validation, and testing results of evaluating a **Vision Transformer (ViT-B/16)** against the **ResNet50 (Branch A)** baseline on the Tiny GenImage dataset using the Leave-One-Generator-Out (LOGO) benchmark protocol (`imagenet_ai_0419_biggan` held out).

---

## 1. Executive Summary & Benchmark Highlights

| Metric | ResNet50 (CNN Baseline) | ViT-B/16 (Vision Transformer) | Absolute Improvement |
| :--- | :---: | :---: | :---: |
| **Held-Out Test Accuracy (BigGAN)** | 85.08% | **89.06%** | **+3.98%** |
| **Held-Out Test Macro F1** | 0.8493 | **0.8906** | **+0.0413** |
| **Held-Out Test ROC-AUC** | 0.9576 | **0.9624** | **+0.0048** |
| **Fake / AI Detection Recall** | 75.08% | **89.60%** | **+14.52%** |
| **Missed AI Images (False Negatives)** | 623 / 2,500 | **260 / 2,500** | **-58.3% fewer misses** |
| **In-Distribution Validation Accuracy** | **95.83%** | 89.80% (Best Ep 3) / 92.08% (Ep 5) | — |
| **In-Distribution Validation ROC-AUC** | **0.9933** | 0.9633 (Best Ep 3) / 0.9741 (Ep 4) | — |

---

## 2. Experimental Setup

* **Architecture**: Vision Transformer `vit_b_16` (ImageNet-1K pretrained weights, 86,567,656 parameters, patch size $16 \times 16$, embedding dim $768$, 12 Transformer encoder layers, 12 attention heads).
* **Classification Head**: `Dropout(p=0.3) -> Linear(768, 1)`.
* **Hardware & Acceleration**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) with PyTorch FP16 Automatic Mixed Precision (`torch.amp.autocast`) and `GradScaler`.
* **Optimizer**: AdamW ($\text{LR} = 5 \times 10^{-5}$, weight decay $1 \times 10^{-4}$), Cosine Annealing learning rate schedule down to $\eta_{\text{min}} = 10^{-6}$, gradient clipping ($\le 1.0$).
* **Dataset Partitions**:
  * **Train Set**: 23,999 images across 6 generator families (`vqdm`, `sdv5`, `wukong`, `adm`, `glide`, `midjourney`).
  * **Validation Set**: 6,000 images (3,000 Real, 3,000 AI) across the 6 seen generator families.
  * **Held-Out Test Set**: 5,000 images (2,500 Real, 2,500 AI from `imagenet_ai_0419_biggan`, strictly withheld during training).

---

## 3. Training & Validation Progression

```text
Epoch 01/05 | Train Loss: 0.4039  Acc:  81.57% | Val Loss: 0.3745  Acc:  83.70% | LR: 4.53e-05
Epoch 02/05 | Train Loss: 0.2184  Acc:  91.26% | Val Loss: 0.3298  Acc:  86.48% | LR: 3.31e-05
Epoch 03/05 | Train Loss: 0.1135  Acc:  96.02% | Val Loss: 0.3255  Acc:  89.80% | LR: 1.79e-05 [BEST MODEL SAVED]
Epoch 04/05 | Train Loss: 0.0471  Acc:  98.52% | Val Loss: 0.3716  Acc:  91.75% | LR: 5.68e-06
Epoch 05/05 | Train Loss: 0.0111  Acc:  99.67% | Val Loss: 0.4213  Acc:  92.08% | LR: 1.00e-06
```

![ViT Training Progression](imagenet_ai_0419_biggan/training_progression.png)

---

## 4. Detailed Test Set Benchmark (Held-Out BigGAN, $N = 5,000$)

| Evaluation Metric | ResNet50 (Branch A CNN) | ViT-B/16 (Vision Transformer) | Delta |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 85.08% | **89.06%** | **+3.98%** |
| **Macro Precision** | 86.54% | **89.06%** | **+2.52%** |
| **Macro Recall** | 85.08% | **89.06%** | **+3.98%** |
| **Macro F1-Score** | 0.8493 | **0.8906** | **+0.0413** |
| **ROC-AUC** | 0.9575 | **0.9624** | **+0.0049** |
| **PR-AUC** | 0.9442 | **0.9633** | **+0.0191** |
| **Real Precision** | 79.23% | **89.49%** | **+10.26%** |
| **Real Recall** | **95.08%** | 88.52% | -6.56% |
| **Real F1-Score** | 0.8644 | **0.8900** | **+0.0256** |
| **Fake / AI Precision** | **93.85%** | 88.64% | -5.21% |
| **Fake / AI Recall** | 75.08% | **89.60%** | **+14.52%** |
| **Fake / AI F1-Score** | 0.8342 | **0.8912** | **+0.0570** |

![ResNet50 vs ViT Benchmark](resnet50_vs_vit_benchmark.png)

---

## 5. Confusion Matrix Comparison

### ResNet50 (CNN Baseline)
```text
                  Predicted Real    Predicted AI      Total
Actual Real           2,377              123          2,500
Actual AI (Fake)        623            1,877          2,500
Total                 3,000            2,000          5,000
```

### ViT-B/16 (Vision Transformer)
```text
                  Predicted Real    Predicted AI      Total
Actual Real           2,213              287          2,500
Actual AI (Fake)        260            2,240          2,500
Total                 2,473            2,527          5,000
```

---

## 6. Artifact Files

* Training & evaluation script: [`vit_detector.py`](../../vit_detector.py)
* Comparison chart generator: [`generate_comparison_chart.py`](../../generate_comparison_chart.py)
* Metrics JSON: [`vit_metrics_summary.json`](imagenet_ai_0419_biggan/vit_metrics_summary.json)
* Training history JSON: [`training_history.json`](imagenet_ai_0419_biggan/training_history.json)
* Unified comparison table: [`final_model_comparison.csv`](../../final_model_comparison.csv)
