import json
import random
from pathlib import Path
from PIL import Image, ImageDraw
import onnx
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

random.seed(42)
torch.manual_seed(42)

DATA_DIR = Path("site_dataset")
CLASSES = ["aac_blocks", "cement_bags", "steel_rebars"]
USE_PLACEHOLDER_IF_EMPTY = True

def create_placeholder_dataset():
    for split, count in [("train", 35), ("val", 10)]:
        for cls in CLASSES:
            folder = DATA_DIR / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            if any(folder.glob("*.jpg")):
                continue
            for i in range(count):
                if cls == "aac_blocks":
                    base = (210 + random.randint(-15, 15), 212 + random.randint(-15, 15), 215 + random.randint(-15, 15))
                    img = Image.new("RGB", (224, 224), base)
                    draw = ImageDraw.Draw(img)
                    for y in range(20, 224, 52):
                        draw.rectangle([15, y, 209, y + 40], outline=(130, 135, 140), width=3)
                elif cls == "cement_bags":
                    base = (195 + random.randint(-20, 20), 155 + random.randint(-20, 20), 110 + random.randint(-15, 15))
                    img = Image.new("RGB", (224, 224), base)
                    draw = ImageDraw.Draw(img)
                    draw.rounded_rectangle([35, 45, 189, 179], radius=24, fill=(175, 130, 85), outline=(90, 65, 40), width=4)
                    draw.line([55, 112, 169, 112], fill=(235, 195, 130), width=6)
                else:  # steel_rebars
                    base = (55 + random.randint(-15, 15), 62 + random.randint(-15, 15), 72 + random.randint(-15, 15))
                    img = Image.new("RGB", (224, 224), base)
                    draw = ImageDraw.Draw(img)
                    for x in range(25, 210, 22):
                        draw.line([x, 10, x + random.randint(-4, 4), 214], fill=(150, 160, 172), width=7)
                img.save(folder / f"{cls}_{i}.jpg")

if USE_PLACEHOLDER_IF_EMPTY:
    create_placeholder_dataset()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=tf)
val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=tf)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(train_ds.classes))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

for ep in range(1, 5):
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    print(f"Epoch {ep}/4 | Val Acc: {correct / max(1, total):.4f}")

model.eval()
with open("site_labels.json", "w", encoding="utf-8") as f:
    json.dump(train_ds.classes, f, indent=2)

torch.onnx.export(
    model,
    torch.randn(1, 3, 224, 224),
    "site_classifier.onnx",
    opset_version=18,
    input_names=["input"],
    output_names=["logits"],
)
onnx.checker.check_model("site_classifier.onnx")
print("DONE: site_classifier.onnx and site_labels.json created!")
