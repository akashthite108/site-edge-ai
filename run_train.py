import json
import random
from pathlib import Path
from PIL import Image
import onnx
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

random.seed(42)
torch.manual_seed(42)

d = Path("retail_dataset")
classes = ["beverage_can", "snack_pack", "soap_bar"]
colors = [(220, 60, 60), (60, 180, 75), (60, 120, 220)]

for split, count in [("train", 30), ("val", 10)]:
    for idx, cls in enumerate(classes):
        folder = d / split / cls
        folder.mkdir(parents=True, exist_ok=True)
        r0, g0, b0 = colors[idx % 3]
        for i in range(count):
            rgb = (
                max(0, min(255, r0 + random.randint(-25, 25))),
                max(0, min(255, g0 + random.randint(-25, 25))),
                max(0, min(255, b0 + random.randint(-25, 25))),
            )
            Image.new("RGB", (224, 224), rgb).save(folder / f"{cls}_{i}.jpg")

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(d / "train", transform=tf)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

for ep in range(1, 4):
    model.train()
    for x, y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    print(f"Epoch {ep}/3 done")

model.eval()
with open("labels.json", "w", encoding="utf-8") as f:
    json.dump(train_ds.classes, f, indent=2)

torch.onnx.export(
    model,
    torch.randn(1, 3, 224, 224),
    "retail_classifier.onnx",
    opset_version=17,
    input_names=["input"],
    output_names=["logits"],
)
onnx.checker.check_model(onnx.load("retail_classifier.onnx"))
print("CREATED labels.json and retail_classifier.onnx")