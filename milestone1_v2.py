import random, json
from pathlib import Path
from PIL import Image
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as T
import matplotlib.pyplot as plt

ROOT = Path(r"D:\VSB-TUO\machine learning\kaggle_cache\datasets\hereisburak\pins-face-recognition\versions\1\105_classes_pins_dataset")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PinsDataset(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        dirs = sorted(d for d in Path(root).iterdir() if d.is_dir())
        self.classes = [d.name for d in dirs]
        self.samples = [(p, i) for i, d in enumerate(dirs) for p in d.glob("*.jpg")]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class BaselineCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 12 * 12, 256), nn.ReLU(),
            nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def confusion_matrix(preds, targets, C):
    return torch.bincount(targets * C + preds, minlength=C * C).reshape(C, C)


def metrics_from_cm(cm):
    cm = cm.double(); tp = cm.diag()
    fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    prec = tp / (tp + fp).clamp(min=1); rec = tp / (tp + fn).clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-12)
    return dict(acc=(tp.sum() / cm.sum()).item(), precision=prec.mean().item(),
                recall=rec.mean().item(), f1=f1.mean().item())


def run_epoch(model, dl, criterion, num_classes, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, n = 0.0, 0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
            cm += confusion_matrix(logits.argmax(1).cpu(), y.cpu(), num_classes)
    m = metrics_from_cm(cm)
    m["loss"] = total_loss / n
    return m


def main():
    print("Device:", device)
    tf = T.Compose([T.Resize((96, 96)), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    full = PinsDataset(ROOT, tf)
    num_classes = len(full.classes)
    print("Images:", len(full), "Classes:", num_classes)

    # stratified split 70 / 15 / 15  (train + val used for NN training, test held out)
    by_class = {}
    for i, (_, y) in enumerate(full.samples):
        by_class.setdefault(y, []).append(i)
    random.seed(42)
    train_idx, val_idx, test_idx = [], [], []
    for idxs in by_class.values():
        random.shuffle(idxs)
        n_tr, n_va = int(0.70 * len(idxs)), int(0.15 * len(idxs))
        train_idx += idxs[:n_tr]
        val_idx += idxs[n_tr:n_tr + n_va]
        test_idx += idxs[n_tr + n_va:]
    json.dump(dict(train=train_idx, val=val_idx, test=test_idx), open("split.json", "w"))
    print(f"train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)}")

    train_dl = DataLoader(Subset(full, train_idx), batch_size=64, shuffle=True,
                          num_workers=4, pin_memory=True)
    val_dl = DataLoader(Subset(full, val_idx), batch_size=64, shuffle=False,
                        num_workers=4, pin_memory=True)

    test_dl = DataLoader(Subset(full, test_idx), batch_size=64, shuffle=False,
                         num_workers=4, pin_memory=True)

    # visualize one batch
    x, y = next(iter(train_dl))
    print("Batch:", x.shape, y.shape)
    grid = (x[:8] * 0.5 + 0.5).permute(0, 2, 3, 1)
    fig, axs = plt.subplots(1, 8, figsize=(20, 3))
    for a, im, lb in zip(axs, grid, y[:8]):
        a.imshow(im)
        a.set_title(full.classes[lb][5:17])
        a.axis("off")
    plt.savefig("batch.png")
    plt.show()

    criterion = nn.CrossEntropyLoss()

    # overfit sanity check (16 samples)
    model = BaselineCNN(num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tiny_dl = DataLoader(Subset(full, train_idx[:16]), batch_size=16, shuffle=True)
    for ep in range(100):
        r = run_epoch(model, tiny_dl, criterion, num_classes, opt)
        if ep % 10 == 0:
            print(f"[overfit] ep {ep}: loss {r['loss']:.4f} acc {r['acc']:.2f}")
        if r["loss"] < 1e-3 and r["acc"] == 1.0:
            print(f"[overfit] done at ep {ep}: loss {r['loss']:.5f} acc {r['acc']:.2f}")
            break

    # full baseline training
    model = BaselineCNN(num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = {k: [] for k in ["tr_loss", "tr_acc", "va_loss", "va_acc", "va_f1"]}
    best_f1, best_state = -1, None
    for ep in range(15):
        tr = run_epoch(model, train_dl, criterion, num_classes, opt)
        va = run_epoch(model, val_dl, criterion, num_classes)
        history["tr_loss"].append(tr["loss"]); history["tr_acc"].append(tr["acc"])
        history["va_loss"].append(va["loss"]); history["va_acc"].append(va["acc"]); history["va_f1"].append(va["f1"])
        if va["f1"] > best_f1:   # keep best checkpoint by validation macro-F1
            best_f1 = va["f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"ep {ep}: train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} P {va['precision']:.3f} "
              f"R {va['recall']:.3f} F1 {va['f1']:.3f}")

    # final test evaluation (test set touched only once, with best-val checkpoint)
    model.load_state_dict(best_state)
    te = run_epoch(model, test_dl, criterion, num_classes)
    print(f"[TEST] loss {te['loss']:.3f} acc {te['acc']:.3f} P {te['precision']:.3f} "
          f"R {te['recall']:.3f} F1 {te['f1']:.3f}")

    # curves
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(history["tr_loss"], label="train"); a1.plot(history["va_loss"], label="val")
    a1.set_title("Loss"); a1.set_xlabel("epoch"); a1.legend()
    a2.plot(history["tr_acc"], label="train"); a2.plot(history["va_acc"], label="val")
    a2.set_title("Accuracy"); a2.set_xlabel("epoch"); a2.legend()
    plt.tight_layout()
    plt.savefig("curves.png")
    plt.show()
    
if __name__ == "__main__":
    main()