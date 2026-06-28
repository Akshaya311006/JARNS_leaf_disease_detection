import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from transformers import ViTModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Labels to skip
SKIP_LABELS = {
    "nitrogen", "phosphorus", "potassium",
    "nitrogen(n)", "phosphorus(p)", "potassium(k)",
    "n", "p", "k"
}

# ----------------------------------------------
# Model Definition
# ----------------------------------------------
class ViTMultiLabel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        self.classifier = nn.Linear(self.vit.config.hidden_size, num_classes)

    def forward(self, x):
        features = self.vit(pixel_values=x).pooler_output
        return self.classifier(features)

# ----------------------------------------------
# Load Model (ultra clean)
# ----------------------------------------------
def load_trained_model(model_path="leaf_model_ultra_clean.pth"):
    checkpoint = torch.load(model_path, map_location=DEVICE)

    model_state = checkpoint["model_state"]
    classes = checkpoint["classes"]

    # default transform used during training
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    model = ViTMultiLabel(num_classes=len(classes))
    model.load_state_dict(model_state)
    model.to(DEVICE)
    model.eval()

    return model, transform, classes

# ----------------------------------------------
# Inference
# ----------------------------------------------
def predict_leaf_disease(model, transform, classes, image: Image.Image):
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    sorted_idx = probs.argsort()[::-1]

    # Choose first NON-N/P/K label
    for idx in sorted_idx:
        lbl = classes[idx].lower().strip()
        if lbl not in SKIP_LABELS:
            return classes[idx], float(probs[idx])

    # fallback
    best_idx = sorted_idx[0]
    return classes[best_idx], float(probs[best_idx])
