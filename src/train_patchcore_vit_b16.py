import os
import numpy as np

import torch
import torch.nn.functional as F

from torchvision import models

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

OUTPUT_DIR = "/home/ubuntu/wafer-project/model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ViT-B/16은 patch token 개수가 ResNet feature patch보다 적지만
# feature dimension이 768이라 메모리를 꽤 쓴다.
MAX_MEMORY_PATCHES = 50000
PATCHES_PER_BATCH = 1000
SCORE_CHUNK_SIZE = 1024

# image-level anomaly score 방식
# "max" 또는 "topk_mean"
SCORE_MODE = "topk_mean"
TOPK = 5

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

patchcore_train_loader = data["patchcore_train_loader"]  # 정상 train만 사용
val_loader = data["val_loader"]
test_loader = data["test_loader"]

print("Normal train size:", len(patchcore_train_loader.dataset))
print("Validation size:", len(val_loader.dataset))
print("Test size:", len(test_loader.dataset))

sample_images, _ = next(iter(patchcore_train_loader))
INPUT_SIZE = sample_images.shape[-1]

print("Input image size:", INPUT_SIZE)

if INPUT_SIZE != 224:
    raise ValueError(
        "ViT-B/16 pretrained PatchCore는 IMG_SIZE=224를 추천합니다. "
        "preprocess_lswmd.py에서 IMG_SIZE = 224로 설정하세요."
    )


# =========================================================
# 4. ViT-B/16 feature extractor 생성
# =========================================================

# PatchCore는 보통 pretrained feature를 사용한다.
weights = models.ViT_B_16_Weights.IMAGENET1K_V1
vit = models.vit_b_16(weights=weights)

vit = vit.to(DEVICE)
vit.eval()

for p in vit.parameters():
    p.requires_grad = False


# =========================================================
# 5. ViT patch token 추출 함수
# =========================================================

@torch.no_grad()
def extract_patch_tokens(images):
    """
    images: [B, 3, 224, 224]

    return:
    patch_tokens: [B, N, D]
        B = batch size
        N = patch token 개수, 224x224 기준 14x14 = 196
        D = ViT-B hidden dimension, 768
    """

    images = images.to(DEVICE, non_blocking=True)
    images = imagenet_normalize(images)

    B = images.shape[0]

    # torchvision ViT 내부 함수 사용
    # [B, 3, 224, 224] -> [B, 196, 768]
    x = vit._process_input(images)

    # class token 추가
    cls_token = vit.class_token.expand(B, -1, -1)
    x = torch.cat((cls_token, x), dim=1)

    # Transformer encoder 통과
    x = vit.encoder(x)

    # class token 제외, patch token만 사용
    patch_tokens = x[:, 1:, :]  # [B, 196, 768]

    # 거리 계산 안정화를 위해 L2 normalize
    patch_tokens = F.normalize(patch_tokens, dim=-1)

    return patch_tokens


# =========================================================
# 6. Memory bank 생성
# =========================================================

@torch.no_grad()
def build_memory_bank(loader):
    """
    정상 train wafer에서 ViT patch token을 뽑아 memory bank 생성.
    """

    memory_chunks = []
    total_patches = 0

    for images, labels in tqdm(loader, desc="Building ViT memory bank"):
        tokens = extract_patch_tokens(images)  # [B, N, D]
        tokens = tokens.reshape(-1, tokens.shape[-1])  # [B*N, D]

        num_tokens = tokens.shape[0]
        sample_size = min(PATCHES_PER_BATCH, num_tokens)

        idx = torch.randperm(num_tokens, device=DEVICE)[:sample_size]
        sampled = tokens[idx].detach().cpu()

        memory_chunks.append(sampled)
        total_patches += sample_size

        # 너무 커지면 중간에 줄임
        if total_patches > MAX_MEMORY_PATCHES * 2:
            memory_bank = torch.cat(memory_chunks, dim=0)

            idx = torch.randperm(memory_bank.shape[0])[:MAX_MEMORY_PATCHES]
            memory_bank = memory_bank[idx]

            memory_chunks = [memory_bank]
            total_patches = memory_bank.shape[0]

    memory_bank = torch.cat(memory_chunks, dim=0)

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
    ViT patch token과 정상 memory bank token 사이의 거리로
    image-level anomaly score 계산.
    """

    tokens = extract_patch_tokens(images)  # [B, N, D]

    B, N, D = tokens.shape
    flat_tokens = tokens.reshape(B * N, D)

    memory_bank_t = memory_bank.T  # [D, M]

    token_scores = []

    for start in range(0, flat_tokens.shape[0], SCORE_CHUNK_SIZE):
        end = start + SCORE_CHUNK_SIZE

        chunk = flat_tokens[start:end]  # [chunk, D]

        # normalize된 vector이므로 cosine similarity 사용
        similarity = chunk @ memory_bank_t  # [chunk, M]
        max_similarity = similarity.max(dim=1).values

        # cosine distance를 L2 distance 형태로 변환
        distance = torch.sqrt(
            torch.clamp(2.0 - 2.0 * max_similarity, min=0.0)
        )

        token_scores.append(distance)

    token_scores = torch.cat(token_scores, dim=0)
    token_scores = token_scores.reshape(B, N)  # [B, 196]

    if SCORE_MODE == "max":
        image_scores = token_scores.max(dim=1).values

    elif SCORE_MODE == "topk_mean":
        k = min(TOPK, token_scores.shape[1])
        image_scores = torch.topk(token_scores, k=k, dim=1).values.mean(dim=1)

    else:
        raise ValueError(f"Unknown SCORE_MODE: {SCORE_MODE}")

    return image_scores


@torch.no_grad()
def get_scores_and_labels(loader, memory_bank, desc):
    all_scores = []
    all_labels = []

    for images, labels in tqdm(loader, desc=desc):
        scores = score_batch(images, memory_bank)

        all_scores.extend(scores.detach().cpu().numpy())
        all_labels.extend(labels.numpy())

    return np.array(all_scores), np.array(all_labels)


# =========================================================
# 8. Threshold 선택 및 평가
# =========================================================

def find_best_threshold(y_true, scores):
    """
    validation set에서 F1-score가 가장 높은 threshold 선택.
    score >= threshold이면 defect로 판단.
    """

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
    # 1. 정상 train data로 memory bank 생성
    memory_bank = build_memory_bank(patchcore_train_loader)

    torch.save(
        memory_bank.detach().cpu(),
        os.path.join(OUTPUT_DIR, "patchcore_vit_b16_memory_bank.pt")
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

    print("\nValidation Result - PatchCore + ViT-B/16")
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

    print("\nTest Result - PatchCore + ViT-B/16")
    print(f"Accuracy  : {test_acc:.4f}")
    print(f"Precision : {test_precision:.4f}")
    print(f"Recall    : {test_recall:.4f}")
    print(f"F1-score  : {test_f1:.4f}")
    print(f"AUROC     : {test_auroc:.4f}")

    # 5. 결과 저장
    np.savez(
        os.path.join(OUTPUT_DIR, "patchcore_vit_b16_scores.npz"),
        val_scores=val_scores,
        val_labels=val_labels,
        test_scores=test_scores,
        test_labels=test_labels,
        threshold=best_threshold,
    )

    print("\nSaved results to:", OUTPUT_DIR)