import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import clip
from PIL import Image
import requests
import json
import os
import matplotlib.pyplot as plt
import io

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Hateful Meme Detector",
    page_icon="🔍",
    layout="centered"
)

# ── Model Architecture (must match Kaggle) ────────────────────
class FusedMLPv2(nn.Module):
    def __init__(self, input_dim=1025, dropout=0.4):
        super(FusedMLPv2, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )
    def forward(self, x):
        return self.network(x)

# ── Load Model from HuggingFace ───────────────────────────────
@st.cache_resource
def load_models():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load CLIP
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)
    clip_model.eval()

    # Download fused MLP weights from HuggingFace
    hf_url = "https://huggingface.co/fionaghosh/hateful-memes-clip-mlp/resolve/main/fused_mlp_v2.pt"
    weights_path = "fused_mlp_v2.pt"

    if not os.path.exists(weights_path):
        with st.spinner("Downloading model weights..."):
            r = requests.get(hf_url)
            with open(weights_path, 'wb') as f:
                f.write(r.content)

    mlp = FusedMLPv2().to(device)
    mlp.load_state_dict(torch.load(weights_path, map_location=device))
    mlp.eval()

    return clip_model, clip_preprocess, mlp, device


def get_embeddings(image, caption, clip_model, clip_preprocess, device):
    # Image embedding
    img_tensor = clip_preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        img_emb = clip_model.encode_image(img_tensor)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

    # Text embedding
    text_token = clip.tokenize([caption], truncate=True).to(device)
    with torch.no_grad():
        txt_emb = clip_model.encode_text(text_token)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)

    # Cosine similarity
    cos_sim = (img_emb * txt_emb).sum(dim=-1, keepdim=True)

    # Fuse
    fused = torch.cat([img_emb, txt_emb, cos_sim], dim=1)
    return fused, img_emb, txt_emb, cos_sim.item()


def plot_contributions(img_pct, txt_pct, cos_pct, is_hateful):
    fig, ax = plt.subplots(figsize=(6, 3))
    color = '#F44336' if is_hateful else '#4CAF50'
    bars = ax.barh(
        ['Cosine\nSimilarity', 'Text\n(CLIP)', 'Image\n(CLIP)'],
        [cos_pct, txt_pct, img_pct],
        color=['#4CAF50', '#FF9800', '#2196F3'],
        edgecolor='black', linewidth=0.6
    )
    for bar, val in zip(bars, [cos_pct, txt_pct, img_pct]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=10, fontweight='bold')
    ax.set_xlim(0, 100)
    ax.set_xlabel('Contribution (%)')
    ax.set_title('Feature Contribution', fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    return fig


# ── UI ────────────────────────────────────────────────────────
st.title(" Hateful Meme Detector")
st.markdown("""
A **multimodal AI classifier** that detects hateful memes by jointly 
reasoning over image and caption — because neither alone is enough.

*Built with CLIP + MLP fusion | AUC 0.72 on Facebook Hateful Memes dataset*
""")

st.divider()

# Load models
clip_model, clip_preprocess, mlp, device = load_models()
st.success(" Model loaded")

# Input section
col1, col2 = st.columns([1, 1])

with col1:
    uploaded = st.file_uploader("Upload a meme image", type=['jpg', 'jpeg', 'png'])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Meme", use_container_width=True)

with col2:
    caption = st.text_area(
        "Enter the meme caption",
        placeholder="Type or paste the text from the meme...",
        height=150
    )
    predict_btn = st.button(" Analyse Meme", type="primary", use_container_width=True)

st.divider()

# Prediction
if predict_btn:
    if not uploaded:
        st.warning("Please upload a meme image.")
    elif not caption.strip():
        st.warning("Please enter the meme caption.")
    else:
        with st.spinner("Analysing..."):
            fused, img_emb, txt_emb, cos_sim = get_embeddings(
                image, caption, clip_model, clip_preprocess, device
            )
            with torch.no_grad():
                logits = mlp(fused)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]

        prob_hateful     = probs[1]
        prob_not_hateful = probs[0]
        is_hateful       = prob_hateful > 0.5
        confidence       = max(prob_hateful, prob_not_hateful)

        # Result
        if is_hateful:
            st.error(f" HATEFUL — Confidence: {prob_hateful*100:.1f}%")
        else:
            st.success(f" NOT HATEFUL — Confidence: {prob_not_hateful*100:.1f}%")

        # Probability bar
        col_a, col_b = st.columns(2)
        col_a.metric("Not Hateful", f"{prob_not_hateful*100:.1f}%")
        col_b.metric("Hateful",     f"{prob_hateful*100:.1f}%")

        st.progress(float(prob_hateful), text="Hateful probability")

        # Cosine similarity insight
        st.divider()
        st.subheader("🔬 Why did the model decide this?")

        cos_display = (cos_sim + 1) / 2 * 100  # scale to 0-100 for display
        st.metric(
            "Image-Text Semantic Alignment (Cosine Similarity)",
            f"{cos_sim:.3f}",
            help="Low score = image and text are semantically mismatched, a strong signal for hateful content"
        )

        if cos_sim < 0.2:
            st.info(" Low alignment — image and text point in different semantic directions. "
                    "This mismatch is the primary signal the model uses to flag hateful content.")
        elif cos_sim < 0.4:
            st.info(" Moderate alignment — some semantic connection between image and text.")
        else:
            st.info(" High alignment — image and text are semantically consistent, "
                    "typical of non-hateful memes.")

        # Contribution chart
        # Approximate contributions based on SHAP findings
        img_pct = 10.4
        txt_pct = 8.7
        cos_pct = 81.0
        fig = plot_contributions(img_pct, txt_pct, cos_pct, is_hateful)
        st.pyplot(fig)

        st.caption(
            "Contribution percentages are derived from SHAP analysis across 100 dev set samples. "
            "Cosine similarity between CLIP image and text embeddings drives 81% of model decisions."
        )

# Footer
st.divider()
st.markdown("""
<small>
Built by Fiona Ghosh | Master of Data Science, Deakin University  
Model: CLIP ViT-B/32 + Fused MLP | Dataset: Facebook Hateful Memes (Kiela et al., 2020)  
[GitHub](https://github.com/fionaghosh) | [LinkedIn](https://linkedin.com/in/fiona-ghosh)
</small>
""", unsafe_allow_html=True)