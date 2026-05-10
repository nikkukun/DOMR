# DOMR: Establishing Cross-View Segmentation via Dense Object Matching

> **DOMR: Establishing Cross-View Segmentation via Dense Object Matching**  
> *Jitong Liao, Yulu Gao, Shaofei Huang, Jialin Gao, Jie Lei, Ronghua Liang, Si Liu*  
> *ACM Multimedia 2025* 🎉

[![Paper](https://img.shields.io/badge/Paper-MM%202025-blue)](https://dl.acm.org/doi/abs/10.1145/3746027.3755297)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)](../LICENSE)

Official implementation of **DOMR**, a dense object matching framework for cross-view (ego–exo) segmentation built on SAM 2 and YOLO-UniOW.

> 📬 **2025-07-06** — Paper accepted to ACM Multimedia 2025!

---

## ⚙️ Installation

### 1. Install PyTorch

```bash
pip install torch>=2.5.1 torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Install SAM 2

Follow the [official SAM 2 guide](https://github.com/facebookresearch/sam2#installation):

```bash
git clone https://github.com/facebookresearch/sam2.git ../sam2
cd ../sam2
SAM2_BUILD_CUDA=0 pip install -e ".[notebooks]"
cd ../code/submission
```

### 3. Install Dependencies

```bash
pip install pycocotools opencv-python tqdm numpy mmengine mmdet
```

### 4. Prepare Checkpoints

Place all model weights under `ckpts/`. Expected files:

| File | Source | Purpose |
|------|--------|---------|
| `sam2.1_hiera_base_plus.pt` | [SAM 2.1](https://github.com/facebookresearch/sam2#model-description) | SAM 2 backbone |
| `yolo_uniow_s_lora_bn_5e-4_100e_8gpus_obj365v1_goldg_train_lvis_minival.pth` | [YOLO-UniOW](https://github.com/xxx/YOLO-UniOW) | Object detector |
| `domr_onestage.pth` | Ours | Pre-trained one-stage matching |
| `domr_twostage.pth` | Ours | Fine-tuned two-stage model |

```bash
mkdir -p ckpts
# Download and place above files into ckpts/
```

---

## 📦 Data Preparation

```
data/
├── downsampled_data/             # Image pairs & annotations
│   └── {take_id}/
│       ├── annotation.json
│       └── aria01_214-1/
├── extracted_data_80/            # Pre-extracted SAM features (train)
├── extracted_data_val_80/        # Pre-extracted SAM features (val)
└── egoexo/
    └── vocab.txt                 # Ego‑Exo vocabulary
```

Update data paths in source files if needed (see [Path Configuration](#-path-configuration)).

---

## 🚀 Training

All scripts run from `src/`, using 4 GPUs with `torch.distributed.launch`.

### One‑Stage Training

```bash
cd submission/src
bash ../scripts/train_onestage.sh
```

**Key parameters in the script:**

| Argument | Default | Description |
|---|---|---|
| `--batch-size` | 2 | Per-GPU batch size |
| `--epochs` | 12 | Total training epochs |
| `--lr` | 1e-4 | Learning rate |
| `--lr-drops` | 8 11 | Epochs for LR decay |
| `--num-proposals` | 160 | Object proposals per image |
| `--n-heads` | 8 | Transformer attention heads |
| `--num-layers` | 6 | Transformer decoder layers |
| `--dim-mask` | 256 | Mask token embedding dim |
| `--dim-text` | 512 | Text embedding dim |
| `--dim-fuse` | 256 | Fusion layer dim |
| `--use-text` | – | Enable text-conditioned matching |
| `--use-intermediate` | – | Use intermediate supervision |
| `--resume` | `../ckpts/domr_onestage.pth` | Resume from checkpoint |

### Two‑Stage Training

```bash
bash ../scripts/train_twostage.sh       # Forward (ego → exo)
bash ../scripts/train_twostage_rev.sh   # Reverse (exo → ego)
```

**Additional parameters:**

| Argument | Default | Description |
|---|---|---|
| `--lr` | 5e-5 | Lower LR for fine-tuning |
| `--freeze-match-params` | – | Freeze one-stage matching params |
| `--topk-in-mask-head` | 1 | Top‑K matches for mask prediction |
| `--reverse-in-mask-head` | – | Swap ego/exo in mask head (reverse) |
| `--load-from` | `../ckpts/domr_onestage.pth` | One-stage checkpoint |

---

## 📊 Pre-trained Models

| Model | Stage | File | Description |
|---|---|---|---|
| DOMR‑B+ | One‑Stage | `domr_onestage.pth` | Cross-attention matching module |
| DOMR‑B+ | Two‑Stage | `domr_twostage.pth` | Full model with mask prediction head |

---

## 📝 Citation

```bibtex
@inproceedings{liao2025domr,
  title     = {{DOMR}: Establishing Cross-View Segmentation via Dense Object Matching},
  author    = {Liao, Jitong and Gao, Yulu and Huang, Shaofei and Gao, Jialin and Lei, Jie and Liang, Ronghua and Liu, Si},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  pages     = {412--421},
  year      = {2025}
}
```

---

## 📄 License

This project is released under the [CC BY‑NC 4.0 License](../LICENSE). Third-party components: [SAM 2](../LICENSE), [YOLO‑UniOW](../LICENSE_cctorch).
