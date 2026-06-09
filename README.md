# 🔍 Training Vision Transformers for Image Retrieval

Fine-tuning DeiT (Data-efficient Image Transformer) for image retrieval using **Contrastive Loss**, **KoLeo-kNN Regularization**, and **Cross-Batch Memory (XBM)**.

## Overview

This project explores improving image retrieval performance by combining a pretrained Vision Transformer with:

- **Contrastive Loss** — learns discriminative embeddings by pulling same-class samples closer and pushing different-class samples apart.
- **KoLeo-kNN Regularization** — a differential entropy regularization based on k-nearest neighbors that encourages uniform distribution of embeddings on the hypersphere.
- **Cross-Batch Memory (XBM)** — a memory bank that stores embeddings across mini-batches, significantly increasing the number of negative pairs available during training.
- **Momentum Encoder** (optional) — a slowly-updated copy of the encoder for more stable XBM embeddings.

## Project Structure

```
├── main.py              # Entry point: argument parsing, model/data/loss setup, training & evaluation
├── engine.py            # Training loop and evaluation (Recall@K computation)
├── regularizer.py       # KoLeo-kNN differential entropy regularization
├── metric.py            # Recall@K metric implementation
├── xbm.py               # Cross-Batch Memory queue & momentum encoder update
├── datasets/
│   ├── __init__.py      # Dataset factory
│   ├── base_dataset.py  # Base dataset with transforms
│   ├── cub200.py        # CUB-200-2011 dataset loader
│   ├── sop.py           # Stanford Online Products dataset loader
│   └── inshop.py        # In-Shop Clothes dataset loader
└── requirements.txt     # Dependencies
```

## Results

### CUB-200-2011

| Method | Recall@1 | Recall@2 | Recall@4 | Recall@8 |
|--------|----------|----------|----------|----------|
| Baseline (KoLeo) | 76.16% | 85.15% | 90.88% | 94.43% |
| **KoLeo-kNN (Ours)** | **75.76%** | **84.25%** | **90.26%** | **93.64%** |

### Stanford Online Products (SOP)

| Method | Recall@1 | Recall@10 | Recall@100 | Recall@1000 |
|--------|----------|-----------|------------|-------------|
| Baseline (KoLeo) | 75.34% | 88.23% | 94.71% | 98.05% |
| **KoLeo-kNN (Ours)** | **78.49%** | **90.42%** | **95.80%** | **98.59%** |

## Requirements

- Python 3.8+
- PyTorch 2.0+ (with CUDA)
- [timm](https://github.com/huggingface/pytorch-image-models)
- [pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning)
- TensorBoard

## Usage

### Training on CUB-200-2011

```bash
python main.py \
  --model deit_small_distilled_patch16_224 \
  --max-iter 2000 \
  --dataset cub200 \
  --data-path CUB_200_2011/CUB_200_2011 \
  --rank 1 2 4 8
```

### Training on Stanford Online Products

```bash
python main.py \
  --model deit_small_distilled_patch16_224 \
  --max-iter 2000 \
  --dataset sop \
  --m 2 \
  --data-path Stanford_Online_Products \
  --rank 1 10 100 1000
```

### Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `deit_small_distilled_patch16_224` | Backbone model from timm |
| `--max-iter` | `2000` | Number of training iterations |
| `--batch-size` | `64` | Batch size |
| `--lr` | `3e-5` | Learning rate |
| `--lambda-reg` | `0.7` | Regularization strength |
| `--margin` | `0.5` | Negative margin for contrastive loss |
| `--memory-ratio` | `1.0` | XBM queue size as ratio of training set |
| `--m` | `0` | Samples per class (0 = random sampling) |
| `--encoder-momentum` | `None` | Momentum for key encoder (e.g., 0.999) |

## Acknowledgements

- [DeiT](https://github.com/facebookresearch/deit) — Data-efficient Image Transformers
- [XBM](https://github.com/msight-tech/research-xbm) — Cross-Batch Memory for Embedding Learning
- [MoCo](https://github.com/facebookresearch/moco) — Momentum Contrast
- [pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning)
