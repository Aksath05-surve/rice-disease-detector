import os
import torch
import torch.nn as nn
import gradio as gr
import numpy as np
import io
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image

# ── DEVICE ──────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── MODEL CLASS ─────────────────────────────────────────────────
class HybridRiceModel(nn.Module):
    def __init__(self, num_classes, dropout=0.40):
        super().__init__()

        dn = models.densenet121(weights="IMAGENET1K_V1")
        dn.classifier = nn.Identity()
        self.densenet = dn

        rn = models.resnet50(weights="IMAGENET1K_V1")
        rn.fc = nn.Identity()
        self.resnet = rn

        mn = models.mobilenet_v2(weights="IMAGENET1K_V1")
        mn.classifier = nn.Identity()
        self.mobilenet = mn

        for m in [self.densenet, self.resnet, self.mobilenet]:
            for p in m.parameters():
                p.requires_grad = False

        self.proj_dn = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.GELU()
        )
        self.proj_rn = nn.Sequential(
            nn.Linear(2048, 512), nn.BatchNorm1d(512), nn.GELU()
        )
        self.proj_mn = nn.Sequential(
            nn.Linear(1280, 512), nn.BatchNorm1d(512), nn.GELU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(1536, 512), nn.BatchNorm1d(512), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),  nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        f1 = self.densenet(x)
        f2 = self.resnet(x)
        f3 = self.mobilenet(x)
        fused = torch.cat([
            self.proj_dn(f1),
            self.proj_rn(f2),
            self.proj_mn(f3)
        ], dim=1)
        return self.classifier(fused)

# ── LOAD MODEL ──────────────────────────────────────────────────
CHECKPOINT_PATH = "hybrid_rice_best.pth"
print(f"Loading model from: {CHECKPOINT_PATH}")

checkpoint  = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
CLASSES     = checkpoint['classes']
NUM_CLASSES = checkpoint['num_classes']

model = HybridRiceModel(NUM_CLASSES).to(DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Model loaded ✅  |  Classes: {CLASSES}")

# ── TRANSFORM ───────────────────────────────────────────────────
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ── SEVERITY ────────────────────────────────────────────────────
def get_severity(pred_class, conf_pct):
    if pred_class == "Healthy":
        return "No Disease 🟢"
    elif conf_pct >= 90:
        return "Severe 🔴"
    elif conf_pct >= 70:
        return "Moderate 🟠"
    elif conf_pct >= 50:
        return "Mild 🟡"
    else:
        return "Uncertain ⚪"

BAR_COLORS = [
    "#E24B4A", "#EF9F27", "#85B7EB",
    "#AFA9EC", "#9FE1CB", "#F4C0D1", "#FAC775"
]

# ── PREDICT ─────────────────────────────────────────────────────
def predict(uploaded_image):
    try:
        if uploaded_image is None:
            return "⚠️ Please upload an image first.", None

        img_tensor = val_transform(uploaded_image).unsqueeze(0).to(DEVICE)

        model.eval()
        with torch.no_grad():
            output = model(img_tensor)
            probs  = torch.softmax(output, dim=1)[0]

        probs_np   = probs.cpu().numpy()
        pred_idx   = int(np.argmax(probs_np))
        pred_class = CLASSES[pred_idx]
        conf_pct   = float(probs_np[pred_idx]) * 100
        severity   = get_severity(pred_class, conf_pct)
        disp_name  = pred_class.replace("_", " ")

        result_md = f"""
## ✅ {disp_name}

| Field | Value |
|---|---|
| **Disease** | {disp_name} |
| **Confidence** | {conf_pct:.1f}% |
| **Severity** | {severity} |
| **Model** | DenseNet121 + ResNet50 + MobileNetV2 |

---
### Top Predictions
"""
        top_k = min(3, len(CLASSES))
        top   = torch.topk(probs, top_k)
        for p, i in zip(top.values, top.indices):
            name = CLASSES[i.item()].replace("_", " ")
            pct  = p.item() * 100
            result_md += f"- **{name}** → {pct:.1f}%\n"

        # Bar chart
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fig.patch.set_facecolor("#F8FAF8")
        ax.set_facecolor("#F8FAF8")

        s_idx    = np.argsort(probs_np)[::-1]
        s_names  = [CLASSES[i].replace("_", " ") for i in s_idx]
        s_probs  = [probs_np[i] * 100 for i in s_idx]
        s_colors = [BAR_COLORS[i % len(BAR_COLORS)] for i in s_idx]

        bars = ax.barh(s_names[::-1], s_probs[::-1],
                       color=s_colors[::-1], height=0.55, edgecolor="none")

        for bar, pct in zip(bars, s_probs[::-1]):
            ax.text(bar.get_width() + 0.5,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct:.1f}%", va="center", ha="left",
                    fontsize=9, color="#444441")

        ax.set_xlim(0, 115)
        ax.set_xlabel("Probability (%)", fontsize=9)
        ax.tick_params(labelsize=9)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.set_title("Class Probabilities", fontsize=11,
                     fontweight="bold", pad=8)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        chart = Image.open(buf).copy()

        return result_md, chart

    except Exception as e:
        import traceback
        return f"❌ Error: {traceback.format_exc()}", None

# ── GRADIO UI ────────────────────────────────────────────────────
with gr.Blocks(title="Rice Leaf Disease Detector",
               theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🌾 Rice Leaf Disease Detector
    **Hybrid CNN Ensemble** — DenseNet-121 + ResNet-50 + MobileNetV2

    Upload a rice leaf photo → click **Analyze** → get disease name, confidence & severity.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Upload Image")
            image_input = gr.Image(
                type="pil", label="Rice leaf image", height=300
            )
            with gr.Row():
                clear_btn   = gr.Button("🗑️ Clear",   variant="secondary")
                analyze_btn = gr.Button("🔍 Analyze", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("### Diagnosis Result")
            result_text  = gr.Markdown(
                "*Upload an image and click Analyze...*"
            )
            chart_output = gr.Image(
                label="Probability Chart", height=300
            )

    analyze_btn.click(
        fn      = predict,
        inputs  = image_input,
        outputs = [result_text, chart_output]
    )

    clear_btn.click(
        fn      = lambda: (None,
                           "*Upload an image and click Analyze...*",
                           None),
        inputs  = [],
        outputs = [image_input, result_text, chart_output]
    )

demo.launch()
