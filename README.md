# 🔍 Hateful Meme Detector — Multimodal Harm Classification

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hateful-memes-app-6s5ejhlsvo8aadg5rbxsoq.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)
![CLIP](https://img.shields.io/badge/CLIP-ViT--B%2F32-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A multimodal AI classifier that detects hateful memes by jointly reasoning over **image and caption together** — because neither modality alone is sufficient. Built on OpenAI's CLIP and a custom fusion MLP, evaluated on the [Facebook Hateful Memes dataset](https://ai.meta.com/tools/hatefulmemes/) (Kiela et al., 2020).

**Live Demo → [hateful-memes-app-6s5ejhlsvo8aadg5rbxsoq.streamlit.app](https://hateful-memes-app-6s5ejhlsvo8aadg5rbxsoq.streamlit.app/)**

---

## Motivation

Memes are inherently multimodal. A caption that appears harmless can become hateful when paired with the right image — and vice versa. This makes meme moderation one of the hardest problems in Trust & Safety, and a purely text-based or image-based classifier fundamentally insufficient.

This project builds and compares four models to quantify exactly how much each modality contributes — and proves that fusion is necessary.

---

## Architecture

```
Meme Image ──► CLIP Image Encoder (ViT-B/32) ──► 512-dim embedding ──┐
                                                                        ├──► Cosine Sim (1-dim)
Meme Caption ──► CLIP Text Encoder (ViT-B/32) ──► 512-dim embedding ──┘        │
                                                        │                        │
                                                        └──── Concatenate ───────┘
                                                               (1025-dim)
                                                                   │
                                                               Fused MLP
                                                                   │
                                                     Hateful / Not Hateful
```

Both image and text are encoded using CLIP's shared embedding space (ViT-B/32), so their representations are semantically aligned. A cosine similarity score between the two embeddings is appended as an explicit feature before passing through the MLP classifier.

---

## Results

| Model | AUC-ROC | Macro F1 |
|---|---|---|
| Image Only (CLIP) | 0.6415 | 0.5960 |
| Text Only (DistilBERT) | 0.6129 | 0.5451 |
| Fused v1 (CLIP image + DistilBERT text) | 0.6908 | 0.6347 |
| **Fused v2 (CLIP image + CLIP text) — Final** | **0.7243** | **0.6383** |

The fused model outperforms both unimodal baselines by a meaningful margin, matching the original Facebook paper's reported baseline (AUC ~0.71) without any end-to-end fine-tuning of the backbone.

---

## Key Finding — SHAP Explainability

SHAP analysis across 100 dev samples revealed that **81% of the model's decision** is driven by the cosine similarity between image and text embeddings — not by either modality alone.

| Feature | SHAP Contribution |
|---|---|
| Cosine Similarity (image ↔ text) | 81.0% |
| Image features (CLIP visual) | 10.4% |
| Text features (CLIP text) | 8.7% |

**Why this makes sense:** Hateful memes deliberately create semantic mismatch — a benign-looking image paired with a charged caption, or vice versa. In CLIP's shared embedding space, this mismatch manifests as low cosine similarity, making it a powerful and interpretable signal for harm detection.

> *"A model that only reads captions would miss harmful memes where the image is doing the work — and a model that only looks at images would miss cases where the text reframes an innocent photo as hateful. The cosine similarity between modalities captures this mismatch directly."*

---

## Streamlit App

The deployed app accepts any meme image + caption and returns:
- **Hateful / Not Hateful** classification
- Confidence score
- Image-text semantic alignment score (cosine similarity)
- Interpretation of what the alignment score means
- Modality contribution chart (derived from SHAP)

**→ [Try the live app](https://hateful-memes-app-6s5ejhlsvo8aadg5rbxsoq.streamlit.app/)**

---

## Repository Structure

```
hateful-memes-app/
├── app.py               # Streamlit application
├── requirements.txt     # Dependencies
└── README.md
```

Model weights are hosted on HuggingFace Hub:  
**→ [fionaghosh/hateful-memes-clip-mlp](https://huggingface.co/fionaghosh/hateful-memes-clip-mlp)**

---

## Run Locally

```bash
# Clone the repo
git clone https://github.com/fionaghosh/hateful-memes-app.git
cd hateful-memes-app

# Install dependencies
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git

# Run the app
streamlit run app.py
```

---

## Dataset

**Facebook Hateful Memes** (Kiela et al., NeurIPS 2020)
- 8,500 train / 500 dev / 1,000 test memes
- Binary labels: hateful (1) / not hateful (0)
- 64/36 class split in training set
- Available via [Kaggle](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset)

---

## Tech Stack

| Component | Technology |
|---|---|
| Image + Text Encoding | OpenAI CLIP ViT-B/32 |
| Fusion Classifier | PyTorch MLP with BatchNorm + Dropout |
| Explainability | SHAP KernelExplainer |
| Deployment | Streamlit Community Cloud |
| Model Hosting | HuggingFace Hub |
| Training Environment | Kaggle Notebooks (GPU T4) |

---

## Limitations & Future Work

- Backbone (CLIP) is frozen — end-to-end fine-tuning would likely push AUC above 0.80
- Model struggles with memes requiring external world knowledge or cultural context (the hardest false negative category)
- Future work: VisualBERT or FLAVA for deeper cross-modal attention; human-in-the-loop flagging for low-confidence predictions

---

## Author

**Fiona Ghosh**   
[LinkedIn](https://linkedin.com/in/fiona-ghosh) · [GitHub](https://github.com/fionaghosh) · [HuggingFace](https://huggingface.co/fionaghosh)

---

## Reference

Kiela, D., Firooz, H., Mohan, A., Goswami, V., Singh, A., Ringshia, P., & Testuggine, D. (2020). *The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes*. NeurIPS 2020.
