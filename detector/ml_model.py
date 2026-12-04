
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np

from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import gc

# Use CPU on Render to avoid GPU-related issues
device = torch.device("cpu")

# Limit CPU threads to reduce resource usage
torch.set_num_threads(1)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# Load EfficientNet-B0
model = models.efficientnet_b0(weights=None)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features, 2
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "deepfake_model.pth"

if not MODEL_PATH.exists():
    raise FileNotFoundError("deepfake_model.pth not found")

state_dict = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

del state_dict
gc.collect()

# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def load_image(image_path):
    image = Image.open(image_path).convert("RGB")

    # Reduce very large images before processing
    image.thumbnail((1600, 1600))

    return image


# Predict image
def predict_image(image_path):

    image = load_image(image_path)

    input_tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():

        output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, predicted = torch.max(probabilities, 1)

    classes = ["Fake", "Real"]

    result = classes[predicted.item()]
    confidence = confidence.item() * 100

    del image, input_tensor, output, probabilities
    gc.collect()

    return result, round(confidence, 2)


# Generate Grad-CAM heatmap
def generate_heatmap(image_path, output_path):

    image = load_image(image_path)
    original_image = image.resize((224, 224))

    input_tensor = transform(image).unsqueeze(0)

    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    layer = model.features[-1]
    hook = layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        output = model(input_tensor)

        predicted = output.argmax(dim=1).item()

        output[0, predicted].backward()

        activation = activations[0]
        gradient = gradients[0]

        weights = gradient.mean(
            dim=(2, 3), keepdim=True
        )

        cam = (weights * activation).sum(
            dim=1, keepdim=True
        )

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

        success = cv2.imwrite(output_path, result)

        if not success:
            raise RuntimeError("Could not save heatmap")

        return output_path

    finally:
        hook.remove()

        model.zero_grad(set_to_none=True)

        del input_tensor
        gc.collect()
