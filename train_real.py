import json
import random
from pathlib import Path
import onnx
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

random.seed(42)
torch.manual_seed(42)

DATA_DIR = Path("real_photos")
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
assert len(classes) == 3, f"Expected 3 class folders in real_photos, found: {classes}"
class_to_idx = {c: i for i, c in enumerate(classes)}

train_samples, val_samples = [], []
for c in classes:
    imgs = [p for p in (DATA_DIR / c).iterdir() if p.suffix.lower() in EXTS]
    assert len(imgs) >= 4, f"Put at least 4 real photos inside real_photos\\{c} (found {len(imgs)})"
    random.shuffle(imgs)
    split = max(1, int(len(imgs) * 0.2))
    val_samples += [(p, class_to_idx[c]) for p in imgs[:split]]
    train_samples += [(p, class_to_idx[c]) for p in imgs[split:]]

print(f"Classes: {classes} | Train: {len(train_samples)} imgs | Val: {len(val_samples)} imgs")

class ListDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        p, y = self.samples[idx]
        img = Image.open(p).convert("RGB")
        return self.transform(img), y

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_loader = DataLoader(ListDataset(train_samples, train_tf), batch_size=8, shuffle=True)
val_loader = DataLoader(ListDataset(val_samples, val_tf), batch_size=8, shuffle=False)

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
for param in model.features.parameters():
    param.requires_grad = False
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=2e-3)

best_acc = 0.0
best_state = None
EPOCHS = 12

for ep in range(1, EPOCHS + 1):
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
    acc = correct / max(1, total)
    print(f"Epoch {ep:02d}/{EPOCHS} | Val Acc: {acc:.4f}")
    if acc >= best_acc:
        best_acc = acc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.eval()

for old in Path(".").glob("site_classifier.onnx*"):
    old.unlink()

with open("site_labels.json", "w", encoding="utf-8") as f:
    json.dump(classes, f, indent=2)

torch.onnx.export(
    model,
    torch.randn(1, 3, 224, 224),
    "site_classifier.onnx",
    opset_version=18,
    input_names=["input"],
    output_names=["logits"],
)
onnx.checker.check_model("site_classifier.onnx")
print(f"DONE! Best Val Acc: {best_acc:.4f} | Updated site_classifier.onnx")
