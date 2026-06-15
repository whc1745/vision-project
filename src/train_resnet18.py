import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from preprocess_lswmd import prepare_lswmd_data


# =========================
# 1. 설정
# =========================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 10
LR = 1e-4
NUM_CLASSES = 2

print("Device:", DEVICE)


# =========================
# 2. 데이터 불러오기
# =========================

data = prepare_lswmd_data()

train_loader = data["train_loader"]
val_loader = data["val_loader"]
test_loader = data["test_loader"]


# =========================
# 3. 모델 정의
# =========================

model = models.resnet18(weights=None)

# 마지막 FC layer를 이진 분류용으로 변경
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, NUM_CLASSES)

model = model.to(DEVICE)


# =========================
# 4. Loss, Optimizer
# =========================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)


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
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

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

for epoch in range(EPOCHS):
    model.train()

    train_loss = 0.0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

    train_loss = train_loss / len(train_loader.dataset)

    val_loss, val_acc, val_precision, val_recall, val_f1, val_auroc = evaluate(
        model,
        val_loader
    )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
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
        torch.save(model.state_dict(), "/home/ubuntu/wafer-project/model/best_resnet18.pt")
        print("Saved best model")


# =========================
# 7. Test 평가
# =========================

print("\nLoading best model...")
model.load_state_dict(torch.load("/home/ubuntu/wafer-project/model/best_resnet18.pt", map_location=DEVICE))

test_loss, test_acc, test_precision, test_recall, test_f1, test_auroc = evaluate(
    model,
    test_loader
)

print("\nTest Result")
print(f"Loss      : {test_loss:.4f}")
print(f"Accuracy  : {test_acc:.4f}")
print(f"Precision : {test_precision:.4f}")
print(f"Recall    : {test_recall:.4f}")
print(f"F1-score  : {test_f1:.4f}")
print(f"AUROC     : {test_auroc:.4f}")