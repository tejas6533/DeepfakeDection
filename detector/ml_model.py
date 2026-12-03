
import torch
import torch.nn as nn
import cv2
import numpy as np
import torch.nn.functional as F

from torchvision import models, transforms
from PIL import Image
from pathlib import Path

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load EfficientNet-B0
model = models.efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features, 2
)

# Load trained weights
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "deepfake_model.pth"

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)
model.eval()

# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Predict image
def predict_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    classes = ["Fake", "Real"]

    result = classes[predicted.item()]

    confidence = confidence.item() * 100

    return result, round(confidence, 2)

def generate_heatmap(image_path, output_path):

    image = Image.open(image_path).convert("RGB")

    original_image = image.resize((224, 224))

    input_tensor = transform(image).unsqueeze(0).to(device)

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    layer = model.features[-1]

    hook = layer.register_forward_hook(forward_hook)

    model.zero_grad()

    output = model(input_tensor)

    predicted = output.argmax(dim=1).item()

    output[0, predicted].backward()

    hook.remove()

    activation = activations[0]
    gradient = gradients[0]

    weights = gradient.mean(dim=(2, 3), keepdim=True)

    cam = (weights * activation).sum(dim=1, keepdim=True)

    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze().detach().cpu().numpy()

    cam = cam - cam.min()

    cam = cam / (cam.max() + 1e-8)

    heatmap = np.uint8(255 * cam)

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    original = cv2.cvtColor(
        np.array(original_image),
        cv2.COLOR_RGB2BGR
    )

    result = cv2.addWeighted(
        original, 0.6,
        heatmap, 0.4,
        0
    )

    cv2.imwrite(output_path, result)

    return output_path
