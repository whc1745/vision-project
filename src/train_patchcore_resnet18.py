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

MAX_MEMORY_PATCHES = 50000       # memory bank 최대 patch 수
PATCHES_PER_BATCH = 1000         # batch마다 memory bank에 넣을 patch 수
SCORE_CHUNK_SIZE = 2048          # 점수 계산 시 한 번에 처리할 patch 수

OUTPUT_DIR = "/home/ubuntu/wafer-project/model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.backends.cudnn.benchmark = True

print("Device:", DEVICE)


# =========================================================
# 2. ImageNet normalization
# =========================================================

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

IMAGENET_MEAN = IMAGENET_MEAN.to(DEVICE)
IMAGENET_STD = IMAGENET_STD.to(DEVICE)


def imagenet_normalize(x):
    return (x - IMAGENET_MEAN) / IMAGENET_STD


# =========================================================
# 3. 데이터 불러오기
# =========================================================

data = prepare_lswmd_data()

patchcore_train_loader = data["patchcore_train_loader"]  # 정상 train만
val_loader = data["val_loader"]
test_loader = data["test_loader"]

print("Normal train size:", len(patchcore_train_loader.dataset))
print("Validation size:", len(val_loader.dataset))
print("Test size:", len(test_loader.dataset))


# =========================================================
# 4. ResNet18 feature extractor 생성
# =========================================================

# PatchCore는 일반적으로 ImageNet pretrained feature를 사용한다.
# 인터넷 연결이 안 되어 pretrained weight 다운로드가 안 되면 여기서 오류가 날 수 있다.
weights = models.ResNet18_Weights.IMAGENET1K_V1
resnet = models.resnet18(weights=weights)

# layer3 feature 사용
# 입력 224x224 기준 layer3 feature map은 대략 14x14
return_nodes = {
    "layer3": "features"
}

feature_extractor = create_feature_extractor(
    resnet,
    return_nodes=return_nodes
)

feature_extractor = feature_extractor.to(DEVICE)
feature_extractor.eval()

for param in feature_extractor.parameters():
    param.requires_grad = False


# =========================================================
# 5. feature patch 추출 함수
# =========================================================

@torch.no_grad()
def extract_patches(images):
    """
    images: [B, 3, H, W]

    return:
    patches: [B, N, C]
        B = batch size
        N = feature map의 patch 수
        C = feature dimension
    """

    images = imagenet_normalize(images)

    outputs = feature_extractor(images)
    features = outputs["features"]  # [B, C, Hf, Wf]

    B, C, Hf, Wf = features.shape

    # [B, C, Hf, Wf] -> [B, Hf, Wf, C] -> [B, N, C]
    patches = features.permute(0, 2, 3, 1).reshape(B, Hf * Wf, C)

    # nearest neighbor 거리 계산 안정화를 위해 L2 normalize
    patches = F.normalize(patches, dim=-1)

    return patches


# =========================================================
# 6. Memory bank 생성
# =========================================================

@torch.no_grad()
def build_memory_bank(loader):
    """
    정상 train 데이터에서 feature patch를 뽑아 memory bank를 만든다.
    전체 patch를 다 저장하면 너무 크기 때문에 random sampling한다.
    """

    memory_chunks = []
    total_patches = 0

    for images, labels in tqdm(loader, desc="Building memory bank"):
        images = images.to(DEVICE, non_blocking=True)

        patches = extract_patches(images)       # [B, N, C]
        patches = patches.reshape(-1, patches.shape[-1])  # [B*N, C]

        # batch에서 일부 patch만 샘플링
        num_patches = patches.shape[0]
        sample_size = min(PATCHES_PER_BATCH, num_patches)

        idx = torch.randperm(num_patches, device=DEVICE)[:sample_size]
        sampled = patches[idx].detach().cpu()

        memory_chunks.append(sampled)
        total_patches += sample_size

        # 너무 커지면 중간에 줄이기
        if total_patches > MAX_MEMORY_PATCHES * 2:
            memory_bank = torch.cat(memory_chunks, dim=0)

            idx = torch.randperm(memory_bank.shape[0])[:MAX_MEMORY_PATCHES]
            memory_bank = memory_bank[idx]

            memory_chunks = [memory_bank]
            total_patches = memory_bank.shape[0]

    memory_bank = torch.cat(memory_chunks, dim=0)

    # 최종 memory bank 크기 제한
    if memory_bank.shape[0] > MAX_MEMORY_PATCHES:
        idx = torch.randperm(memory_bank.shape[0])[:MAX_MEMORY_PATCHES]
        memory_bank = memory_bank[idx]

    memory_bank = memory_bank.to(DEVICE)

    print("Memory bank shape:", memory_bank.shape)

    return memory_bank


# =========================================================
# 7. Anomaly score 계산
# =========================================================

@torch.no_grad()
def score_batch(images, memory_bank):
    """
    각 이미지의 anomaly score 계산.

    방식:
    - 이미지 patch feature와 memory bank feature 간 유사도 계산
    - 각 patch마다 가장 가까운 정상 patch를 찾음
    - 가장 멀리 떨어진 patch의 거리를 image-level anomaly score로 사용
    """

    images = images.to(DEVICE, non_blocking=True)

    patches = extract_patches(images)  # [B, N, C]
    B, N, C = patches.shape

    flat_patches = patches.reshape(B * N, C)

    patch_scores = []

    # memory_bank와 한 번에 계산하면 메모리가 커질 수 있어서 chunk 처리
    memory_bank_t = memory_bank.T  # [C, M]

    for start in range(0, flat_patches.shape[0], SCORE_CHUNK_SIZE):
        end = start + SCORE_CHUNK_SIZE

        chunk = flat_patches[start:end]  # [chunk, C]

        # L2 normalize된 vector이므로
        # cosine similarity 기반 거리 계산
        # dist = sqrt(2 - 2 * cosine_similarity)
        similarity = chunk @ memory_bank_t  # [chunk, M]
        max_similarity = similarity.max(dim=1).values

        distance = torch.sqrt(
            torch.clamp(2.0 - 2.0 * max_similarity, min=0.0)
        )

        patch_scores.append(distance)

    patch_scores = torch.cat(patch_scores, dim=0)  # [B*N]
    patch_scores = patch_scores.reshape(B, N)      # [B, N]

    # 이미지 점수 = 가장 이상한 patch 점수
    image_scores = patch_scores.max(dim=1).values  # [B]

    return image_scores


@torch.no_grad()
def get_scores_and_labels(loader, memory_bank, desc):
    all_scores = []
    all_labels = []

    for images, labels in tqdm(loader, desc=desc):
        scores = score_batch(images, memory_bank)

        all_scores.extend(scores.detach().cpu().numpy())
        all_labels.extend(labels.numpy())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    return all_scores, all_labels


# =========================================================
# 8. threshold 선택
# =========================================================

def find_best_threshold(y_true, scores):
    """
    validation set에서 F1이 가장 높은 threshold를 찾는다.
    score가 threshold 이상이면 defect로 판단.
    """

    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    # precision, recall은 thresholds보다 길이가 1 더 길다.
    precision = precision[:-1]
    recall = recall[:-1]

    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    best_idx = np.argmax(f1)
    best_threshold = thresholds[best_idx]
    best_f1 = f1[best_idx]

    return best_threshold, best_f1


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
    # 1. 정상 train data로 memory bank 생성
    memory_bank = build_memory_bank(patchcore_train_loader)

    torch.save(
        memory_bank.detach().cpu(),
        os.path.join(OUTPUT_DIR, "patchcore_resnet18_memory_bank.pt")
    )

    # 2. validation score 계산
    val_scores, val_labels = get_scores_and_labels(
        val_loader,
        memory_bank,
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

    print("\nValidation Result - PatchCore + ResNet18")
    print(f"Accuracy  : {val_acc:.4f}")
    print(f"Precision : {val_precision:.4f}")
    print(f"Recall    : {val_recall:.4f}")
    print(f"F1-score  : {val_f1:.4f}")
    print(f"AUROC     : {val_auroc:.4f}")

    # 4. test score 계산
    test_scores, test_labels = get_scores_and_labels(
        test_loader,
        memory_bank,
        desc="Scoring test"
    )

    test_acc, test_precision, test_recall, test_f1, test_auroc = evaluate_scores(
        test_labels,
        test_scores,
        best_threshold
    )

    print("\nTest Result - PatchCore + ResNet18")
    print(f"Accuracy  : {test_acc:.4f}")
    print(f"Precision : {test_precision:.4f}")
    print(f"Recall    : {test_recall:.4f}")
    print(f"F1-score  : {test_f1:.4f}")
    print(f"AUROC     : {test_auroc:.4f}")

    # 5. 결과 저장
    np.savez(
        os.path.join(OUTPUT_DIR, "patchcore_resnet18_scores.npz"),
        val_scores=val_scores,
        val_labels=val_labels,
        test_scores=test_scores,
        test_labels=test_labels,
        threshold=best_threshold,
    )

    print("\nSaved results to:", OUTPUT_DIR)