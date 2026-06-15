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
EPOCHS = 2
LR = 1e-4
NUM_CLASSES = 2
USE_AMP = True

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


# ViT는 입력 이미지 크기와 모델 image_size가 같아야 함
sample_images, _ = next(iter(train_loader))
INPUT_SIZE = sample_images.shape[-1]

print("Input image size:", INPUT_SIZE)

if INPUT_SIZE % 16 != 0:
    raise ValueError("ViT-B/16은 입력 크기가 16으로 나누어떨어져야 합니다.")


# =========================
# 3. ViT-B/16 모델 정의
# =========================

# weights=None: ImageNet 사전학습 없이 학습
# image_size=INPUT_SIZE: preprocess_lswmd.py의 IMG_SIZE와 맞춤
model = models.vit_b_16(
    weights=None,
    image_size=INPUT_SIZE
)

# ViT-B/16의 마지막 classifier 교체
in_features = model.heads.head.in_features
model.heads.head = nn.Linear(in_features, NUM_CLASSES)

model = model.to(DEVICE)

# 여기 추가
model.load_state_dict(
    torch.load("/home/ubuntu/wafer-project/model/best_vit_b16.pt", map_location=DEVICE)
)
print("Loaded best_vit_b16.pt")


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
        torch.save(model.state_dict(), "/home/ubuntu/wafer-project/model/best_vit_b16.pt")
        print("Saved best ViT-B/16 model")


# =========================
# 7. Test 평가
# =========================

print("\nLoading best ViT-B/16 model...")

model.load_state_dict(
    torch.load("/home/ubuntu/wafer-project/model/best_vit_b16.pt", map_location=DEVICE)
)

test_loss, test_acc, test_precision, test_recall, test_f1, test_auroc = evaluate(
    model,
    test_loader
)

print("\nTest Result - ViT-B/16")
print(f"Loss      : {test_loss:.4f}")
print(f"Accuracy  : {test_acc:.4f}")
print(f"Precision : {test_precision:.4f}")
print(f"Recall    : {test_recall:.4f}")
print(f"F1-score  : {test_f1:.4f}")
print(f"AUROC     : {test_auroc:.4f}")