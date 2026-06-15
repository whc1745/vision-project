import sys
import pickle
import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.model_selection import train_test_split


# =========================================================
# 1. 설정
# =========================================================

PKL_PATH = "/home/ubuntu/wafer-project/data/LSWMD_labeled_binary.pkl"
IMG_SIZE = 224                  # ResNet, ViT, PatchCore 비교용
BATCH_SIZE = 64
RANDOM_STATE = 42
NUM_WORKERS = 2                 # EC2 Linux면 2~4 가능, 문제 생기면 0으로 변경
USE_WEIGHTED_SAMPLER = True     # 클래스 불균형 보정
USE_IMAGENET_NORM = False       # 처음 실험은 False 추천


# =========================================================
# 2. 오래된 pickle 호환 로더
# =========================================================

def load_lswmd_pickle(path):
    """
    LSWMD.pkl은 오래된 pandas / Python 환경에서 저장된 경우가 많아서
    일반 pd.read_pickle()이 실패할 수 있다.

    1차: pd.read_pickle()
    2차: pickle.load(..., encoding='latin1')
    """

    try:
        print("[INFO] Trying pd.read_pickle...")
        df = pd.read_pickle(path)
        print("[INFO] Loaded with pd.read_pickle")
        return df

    except Exception as e:
        print("[WARN] pd.read_pickle failed:")
        print(e)
        print("[INFO] Trying old pickle compatibility mode...")

    # 오래된 pandas pickle 호환용 alias
    try:
        import pandas.core.indexes as indexes
        import pandas.core.indexes.base as base

        sys.modules["pandas.indexes"] = indexes
        sys.modules["pandas.indexes.base"] = base
    except Exception as e:
        print("[WARN] pandas compatibility alias failed:")
        print(e)

    with open(path, "rb") as f:
        df = pickle.load(f, encoding="latin1")

    print("[INFO] Loaded with pickle.load encoding='latin1'")
    return df


# =========================================================
# 3. failureType 라벨 정리 함수
# =========================================================

def extract_failure_label(x):
    """
    WM-811K의 failureType은 보통 아래처럼 들어있다.

    array([['none']], dtype=object)
    array([['Center']], dtype=object)
    array([], dtype=object)

    이를 단순 문자열로 바꾼다.
    """

    if isinstance(x, np.ndarray):
        if x.size == 0:
            return "unlabeled"
        return str(x.flatten()[0]).strip()

    if isinstance(x, list):
        if len(x) == 0:
            return "unlabeled"
        arr = np.array(x)
        if arr.size == 0:
            return "unlabeled"
        return str(arr.flatten()[0]).strip()

    try:
        if pd.isna(x):
            return "unlabeled"
    except Exception:
        pass

    label = str(x).strip()

    if label in ["", "[]", "nan", "None"]:
        return "unlabeled"

    return label


def make_binary_label(label):
    """
    none = 정상 0
    나머지 failure type = 불량 1
    """

    if label.lower() == "none":
        return 0
    return 1


# =========================================================
# 4. PyTorch Dataset
# =========================================================

class LSWMDDataset(Dataset):
    def __init__(self, dataframe, img_size=224, use_imagenet_norm=False, return_index=False):
        self.df = dataframe.reset_index(drop=True)
        self.img_size = img_size
        self.use_imagenet_norm = use_imagenet_norm
        self.return_index = return_index

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.df)

    def preprocess_wafer_map(self, wafer_map):
        """
        원본 waferMap 값:
        0 = wafer 바깥 영역
        1 = 정상 die
        2 = defect die

        처리:
        [H, W]
        -> float tensor
        -> nearest resize 224x224
        -> 0,1,2 값을 0.0,0.5,1.0으로 scaling
        -> 1채널을 3채널로 복제
        """

        wafer_map = np.array(wafer_map).astype(np.float32)

        # [H, W] -> [1, 1, H, W]
        x = torch.tensor(wafer_map, dtype=torch.float32)
        x = x.unsqueeze(0).unsqueeze(0)

        # discrete wafer map이므로 nearest 사용
        x = F.interpolate(
            x,
            size=(self.img_size, self.img_size),
            mode="nearest"
        )

        # [1, 1, H, W] -> [1, H, W]
        x = x.squeeze(0)

        # 0, 1, 2 -> 0.0, 0.5, 1.0
        x = x / 2.0

        # [1, H, W] -> [3, H, W]
        x = x.repeat(3, 1, 1)

        # ImageNet pretrained 모델 정규화가 필요할 때만 사용
        if self.use_imagenet_norm:
            x = (x - self.mean) / self.std

        return x

    def __getitem__(self, idx):
        wafer_map = self.df.loc[idx, "waferMap"]
        label = self.df.loc[idx, "binary_label"]

        image = self.preprocess_wafer_map(wafer_map)
        label = torch.tensor(label, dtype=torch.long)

        if self.return_index:
            return image, label, idx

        return image, label


# =========================================================
# 5. 전체 전처리 함수
# =========================================================

def prepare_lswmd_data():
    # -------------------------
    # 5-1. pkl 읽기
    # -------------------------
    df = load_lswmd_pickle(PKL_PATH)

    if "failure_label" in df.columns and "binary_label" in df.columns:
        df_labeled = df.copy()
    else:
        df["failure_label"] = df["failureType"].apply(extract_failure_label)
        df_labeled = df[df["failure_label"] != "unlabeled"].copy()
        df_labeled["binary_label"] = df_labeled["failure_label"].apply(make_binary_label)

    print("\n[INFO] Original dataframe")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    required_cols = ["waferMap", "failureType"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in dataframe.")

    # -------------------------
    # 5-2. failureType 문자열 라벨 생성
    # -------------------------
    print("\n[INFO] Extracting failure labels...")
    df["failure_label"] = df["failureType"].apply(extract_failure_label)

    print("\n[INFO] Failure label distribution including unlabeled")
    print(df["failure_label"].value_counts())

    # -------------------------
    # 5-3. unlabeled 제거
    # -------------------------
    df_labeled = df[df["failure_label"] != "unlabeled"].copy()

    print("\n[INFO] Labeled dataframe")
    print("Shape:", df_labeled.shape)

    print("\n[INFO] Failure label distribution after removing unlabeled")
    print(df_labeled["failure_label"].value_counts())

    # -------------------------
    # 5-4. 정상/불량 이진 라벨 생성
    # -------------------------
    df_labeled["binary_label"] = df_labeled["failure_label"].apply(make_binary_label)

    print("\n[INFO] Binary label distribution")
    print(df_labeled["binary_label"].value_counts())
    print("0 = Normal, 1 = Defect")

    # -------------------------
    # 5-5. train / val / test split
    # -------------------------
    train_df, temp_df = train_test_split(
        df_labeled,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df_labeled["binary_label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["binary_label"]
    )

    print("\n[INFO] Split result")
    print("Train:", train_df.shape)
    print(train_df["binary_label"].value_counts())

    print("\nValidation:", val_df.shape)
    print(val_df["binary_label"].value_counts())

    print("\nTest:", test_df.shape)
    print(test_df["binary_label"].value_counts())

    # -------------------------
    # 5-6. Dataset 생성
    # -------------------------
    train_dataset = LSWMDDataset(
        train_df,
        img_size=IMG_SIZE,
        use_imagenet_norm=USE_IMAGENET_NORM
    )

    val_dataset = LSWMDDataset(
        val_df,
        img_size=IMG_SIZE,
        use_imagenet_norm=USE_IMAGENET_NORM
    )

    test_dataset = LSWMDDataset(
        test_df,
        img_size=IMG_SIZE,
        use_imagenet_norm=USE_IMAGENET_NORM
    )

    # -------------------------
    # 5-7. 클래스 불균형 보정 sampler
    # -------------------------
    if USE_WEIGHTED_SAMPLER:
        train_labels = train_df["binary_label"].values.astype(np.int64)

        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / class_counts

        sample_weights = class_weights[train_labels]
        sample_weights = torch.tensor(sample_weights, dtype=torch.float32)

        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=train_sampler,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True
        )

    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    # -------------------------
    # 5-8. PatchCore / PaDiM / EfficientAD용 정상 데이터만 분리
    # -------------------------
    normal_train_df = train_df[train_df["binary_label"] == 0].copy()

    patchcore_train_dataset = LSWMDDataset(
        normal_train_df,
        img_size=IMG_SIZE,
        use_imagenet_norm=USE_IMAGENET_NORM
    )

    patchcore_train_loader = DataLoader(
        patchcore_train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print("\n[INFO] Normal-only train data for PatchCore / PaDiM / EfficientAD")
    print(normal_train_df.shape)

    # -------------------------
    # 5-9. 배치 확인
    # -------------------------
    images, labels = next(iter(train_loader))

    print("\n[INFO] Batch check")
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image min:", images.min().item())
    print("Image max:", images.max().item())
    print("Label sample:", labels[:10].tolist())

    return {
        "df_labeled": df_labeled,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "normal_train_df": normal_train_df,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,
        "patchcore_train_dataset": patchcore_train_dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "patchcore_train_loader": patchcore_train_loader,
    }


# =========================================================
# 6. 실행
# =========================================================

if __name__ == "__main__":
    data = prepare_lswmd_data()

    # 필요하면 정리된 라벨 데이터프레임 저장
    data["df_labeled"].to_pickle("/home/ubuntu/wafer-project/data/LSWMD_labeled_binary.pkl")

    print("\n[INFO] Saved: LSWMD_labeled_binary.pkl")
    print("[INFO] Preprocessing finished.")