import os
import numpy as np

import torch
import torch.nn.functional as F

from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
)

from tqdm import tqdm

from preprocess_lswmd import prepare_lswmd_data


# =========================================================
# 1. 설정
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUTPUT_DIR = "/home/ubuntu/wafer-project/model/outputs_padim_resnet18"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# PaDiM은 정상 feature를 모아서 평균/공분산을 계산하므로
# 너무 많은 정상 데이터를 쓰면 메모리가 커질 수 있다.
MAX_TRAIN_IMAGES = 5000

# ResNet layer3 feature 중 일부 dimension만 사용
# 너무 크면 공분산 계산이 무거워진다.
SELECTED_DIMS = 64

# 공분산 역행렬 안정화용
EPS = 0.01

# image score 계산 방식
# "max" 또는 "topk_mean"
SCORE_MODE = "topk_mean"
TOPK = 5

RANDOM_STATE = 42

torch.backends.cudnn.benchmark = True

print("Device:", DEVICE)


# =========================================================
# 2. ImageNet normalization
# =========================================================

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)


def imagenet_normalize(x):
    return (x - IMAGENET_MEAN) / IMAGENET_STD


# =========================================================
# 3. 데이터 불러오기
# =========================================================

data = prepare_lswmd_data()

normal_train_loader = data["patchcore_train_loader"]  # 정상 train만 사용
val_loader = data["val_loader"]
test_loader = data["test_loader"]

print("Normal train size:", len(normal_train_loader.dataset))
print("Validation size:", len(val_loader.dataset))
print("Test size:", len(test_loader.dataset))


# =========================================================
# 4. ResNet18 feature extractor
# =========================================================

weights = models.ResNet18_Weights.IMAGENET1K_V1
resnet = models.resnet18(weights=weights)

# PaDiM baseline으로 layer3 feature 사용
return_nodes = {
    "layer3": "features"
}

feature_extractor = create_feature_extractor(
    resnet,
    return_nodes=return_nodes
)

feature_extractor = feature_extractor.to(DEVICE)
feature_extractor.eval()

for p in feature_extractor.parameters():
    p.requires_grad = False


# =========================================================
# 5. feature 추출 함수
# =========================================================

selected_idx = None


@torch.no_grad()
def extract_embeddings(images):
    """
    images: [B, 3, H, W]

    return:
    embeddings: [B, L, D]
        L = feature map 위치 개수
        D = 선택된 feature dimension
    """

    global selected_idx

    images = images.to(DEVICE, non_blocking=True)
    images = imagenet_normalize(images)

    outputs = feature_extractor(images)
    features = outputs["features"]  # [B, C, Hf, Wf]

    B, C, Hf, Wf = features.shape

    # 처음 한 번만 사용할 feature dimension 선택
    if selected_idx is None:
        torch.manual_seed(RANDOM_STATE)
        selected_idx = torch.randperm(C)[:SELECTED_DIMS].to(DEVICE)
        print("Feature map shape:", features.shape)
        print("Selected feature dims:", SELECTED_DIMS)

    features = features[:, selected_idx, :, :]  # [B, D, Hf, Wf]

    # [B, D, Hf, Wf] -> [B, Hf, Wf, D] -> [B, L, D]
    embeddings = features.permute(0, 2, 3, 1).reshape(B, Hf * Wf, SELECTED_DIMS)

    return embeddings


# =========================================================
# 6. 정상 feature로 Gaussian 모델 만들기
# =========================================================

@torch.no_grad()
def fit_padim(loader):
    """
    정상 train feature를 모아서 위치별 mean, covariance inverse를 계산한다.

    return:
    mean: [L, D]
    cov_inv: [L, D, D]
    """

    all_embeddings = []
    used_images = 0

    for images, labels in tqdm(loader, desc="Extracting normal features"):
        if used_images >= MAX_TRAIN_IMAGES:
            break

        remain = MAX_TRAIN_IMAGES - used_images

        if images.size(0) > remain:
            images = images[:remain]

        embeddings = extract_embeddings(images)  # [B, L, D]

        all_embeddings.append(embeddings.detach().cpu())

        used_images += images.size(0)

    feature_bank = torch.cat(all_embeddings, dim=0)  # [N, L, D]

    print("Feature bank shape:", feature_bank.shape)

    N, L, D = feature_bank.shape

    # 위치별 평균
    mean = feature_bank.mean(dim=0)  # [L, D]

    # 위치별 공분산
    centered = feature_bank - mean.unsqueeze(0)  # [N, L, D]

    # cov: [L, D, D]
    cov = torch.einsum("nld,nle->lde", centered, centered) / max(N - 1, 1)

    # numerical stability
    eye = torch.eye(D).unsqueeze(0)
    cov = cov + EPS * eye

    # inverse covariance
    cov_inv = torch.linalg.inv(cov)

    mean = mean.to(DEVICE)
    cov_inv = cov_inv.to(DEVICE)

    print("Mean shape:", mean.shape)
    print("Cov inverse shape:", cov_inv.shape)

    return mean, cov_inv


# =========================================================
# 7. anomaly score 계산
# =========================================================

@torch.no_grad()
def score_batch(images, mean, cov_inv):
    """
    각 이미지의 PaDiM anomaly score 계산.

    위치별 Mahalanobis distance를 계산하고,
    image-level score로 변환한다.
    """

    embeddings = extract_embeddings(images)  # [B, L, D]

    diff = embeddings - mean.unsqueeze(0)  # [B, L, D]

    # mahalanobis: [B, L]
    # diff^T cov_inv diff
    dist = torch.einsum("bld,lde,ble->bl", diff, cov_inv, diff)

    dist = torch.sqrt(torch.clamp(dist, min=0.0))

    if SCORE_MODE == "max":
        image_scores = dist.max(dim=1).values

    elif SCORE_MODE == "topk_mean":
        k = min(TOPK, dist.shape[1])
        image_scores = torch.topk(dist, k=k, dim=1).values.mean(dim=1)

    else:
        raise ValueError(f"Unknown SCORE_MODE: {SCORE_MODE}")

    return image_scores


@torch.no_grad()
def get_scores_and_labels(loader, mean, cov_inv, desc):
    all_scores = []
    all_labels = []

    for images, labels in tqdm(loader, desc=desc):
        scores = score_batch(images, mean, cov_inv)

        all_scores.extend(scores.detach().cpu().numpy())
        all_labels.extend(labels.numpy())

    return np.array(all_scores), np.array(all_labels)


# =========================================================
# 8. threshold 선택 및 평가
# =========================================================

def find_best_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    best_idx = np.argmax(f1)

    return thresholds[best_idx], f1[best_idx]


def evaluate_scores(y_true, scores, threshold):
    preds = (scores >= threshold).astype(int)

    acc = accuracy_score(y_true, preds)
    precision = precision_score(y_true, preds, zero_division=0)
    recall = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)

    try:
        auroc = roc_auc_score(y_true, scores)
    except ValueError:
        auroc = 0.0

    return acc, precision, recall, f1, auroc


# =========================================================
# 9. 실행
# =========================================================

if __name__ == "__main__":
    # 1. 정상 데이터로 PaDiM Gaussian 모델 학습
    mean, cov_inv = fit_padim(normal_train_loader)

    torch.save(
        {
            "mean": mean.detach().cpu(),
            "cov_inv": cov_inv.detach().cpu(),
            "selected_idx": selected_idx.detach().cpu(),
            "selected_dims": SELECTED_DIMS,
            "max_train_images": MAX_TRAIN_IMAGES,
            "eps": EPS,
        },
        os.path.join(OUTPUT_DIR, "padim_resnet18_model.pt")
    )

    # 2. validation score 계산
    val_scores, val_labels = get_scores_and_labels(
        val_loader,
        mean,
        cov_inv,
        desc="Scoring validation"
    )

    # 3. validation에서 threshold 선택
    best_threshold, best_val_f1 = find_best_threshold(
        val_labels,
        val_scores
    )

    print("\nValidation threshold search")
    print(f"Best threshold: {best_threshold:.6f}")
    print(f"Best validation F1: {best_val_f1:.4f}")

    val_acc, val_precision, val_recall, val_f1, val_auroc = evaluate_scores(
        val_labels,
        val_scores,
        best_threshold
    )

    print("\nValidation Result - PaDiM + ResNet18")
    print(f"Accuracy  : {val_acc:.4f}")
    print(f"Precision : {val_precision:.4f}")
    print(f"Recall    : {val_recall:.4f}")
    print(f"F1-score  : {val_f1:.4f}")
    print(f"AUROC     : {val_auroc:.4f}")

    # 4. test score 계산
    test_scores, test_labels = get_scores_and_labels(
        test_loader,
        mean,
        cov_inv,
        desc="Scoring test"
    )

    test_acc, test_precision, test_recall, test_f1, test_auroc = evaluate_scores(
        test_labels,
        test_scores,
        best_threshold
    )

    print("\nTest Result - PaDiM + ResNet18")
    print(f"Accuracy  : {test_acc:.4f}")
    print(f"Precision : {test_precision:.4f}")
    print(f"Recall    : {test_recall:.4f}")
    print(f"F1-score  : {test_f1:.4f}")
    print(f"AUROC     : {test_auroc:.4f}")

    # 5. 결과 저장
    np.savez(
        os.path.join(OUTPUT_DIR, "padim_resnet18_scores.npz"),
        val_scores=val_scores,
        val_labels=val_labels,
        test_scores=test_scores,
        test_labels=test_labels,
        threshold=best_threshold,
    )

    print("\nSaved results to:", OUTPUT_DIR)