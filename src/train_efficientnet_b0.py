import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from tqdm import tqdm

from preprocess_lswmd import prepare_lswmd_data


# =========================
# 1. 설정
# =========================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 10
LR = 1e-4
NUM_CLASSES = 2
USE_AMP = True  # CUDA mixed precision 사용

torch.backends.cudnn.benchmark = True

print("Device:", DEVICE)


# =========================
# 2. 데이터 불러오기
# =========================

data = prepare_lswmd_data()

train_loader = data["train_loader"]
val_loader = data["val_loader"]
test_loader = data["test_loader"]

print("Train dataset size:", len(train_loader.dataset))
print("Train batches per epoch:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))


# =========================
# 3. EfficientNet-B0 모델 정의
# =========================

# 처음 baseline은 weights=None 추천
# ImageNet pretrained를 쓰려면 weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 사용
model = models.efficientnet_b0(weights=None)

# EfficientNet-B0의 classifier 구조:
# classifier = Sequential(
#     Dropout,
#     Linear
# )
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

model = model.to(DEVICE)


# =========================
# 4. Loss, Optimizer
# =========================

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=1e-4
)


# =========================
# 5. 평가 함수
# =========================

def evaluate(model, loader):
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    total_loss = 0.0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating", leave=False):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if USE_AMP and DEVICE == "cuda":
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)

    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    try:
        auroc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auroc = 0.0

    return avg_loss, acc, precision, recall, f1, auroc


# =========================
# 6. 학습
# =========================

best_val_f1 = 0.0

if USE_AMP and DEVICE == "cuda":
    scaler = torch.cuda.amp.GradScaler()
else:
    scaler = None

for epoch in range(EPOCHS):
    model.train()

    train_loss = 0.0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch [{epoch + 1}/{EPOCHS}]"
    )

    for images, labels in progress_bar:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        if USE_AMP and DEVICE == "cuda":
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

        train_loss += loss.item() * images.size(0)

        progress_bar.set_postfix({
            "loss": f"{loss.item():.4f}"
        })

    train_loss = train_loss / len(train_loader.dataset)

    val_loss, val_acc, val_precision, val_recall, val_f1, val_auroc = evaluate(
        model,
        val_loader
    )

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Acc: {val_acc:.4f} | "
        f"Precision: {val_precision:.4f} | "
        f"Recall: {val_recall:.4f} | "
        f"F1: {val_f1:.4f} | "
        f"AUROC: {val_auroc:.4f}"
    )

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), "/home/ubuntu/wafer-project/model/best_efficientnet_b0.pt")
        print("Saved best EfficientNet-B0 model")


# =========================
# 7. Test 평가
# =========================

print("\nLoading best EfficientNet-B0 model...")

model.load_state_dict(
    torch.load("/home/ubuntu/wafer-project/model/best_efficientnet_b0.pt", map_location=DEVICE)
)

test_loss, test_acc, test_precision, test_recall, test_f1, test_auroc = evaluate(
    model,
    test_loader
)

print("\nTest Result - EfficientNet-B0")
print(f"Loss      : {test_loss:.4f}")
print(f"Accuracy  : {test_acc:.4f}")
print(f"Precision : {test_precision:.4f}")
print(f"Recall    : {test_recall:.4f}")
print(f"F1-score  : {test_f1:.4f}")
print(f"AUROC     : {test_auroc:.4f}")