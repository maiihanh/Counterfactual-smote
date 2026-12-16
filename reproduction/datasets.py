"""Bộ nạp 8 bộ dữ liệu y tế UCI dùng trong Almeida & Bacao (2025), Bảng 1.

Mỗi hàm trả về (X: DataFrame chỉ gồm cột số, y: Series 1 = lớp dương/bệnh, 0 = âm).
`make_imbalanced` sau đó giữ lại toàn bộ lớp âm và chỉ một tỉ lệ `percentage` của lớp dương,
theo đúng logic hàm `preprocess_liver` trong notebook demo của tác giả.

Các giả định chưa đối chiếu được với PDF bài báo được ghi rõ bằng "GIẢ ĐỊNH".
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.io import arff

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"


def _uci(uci_id):
    """Tải bộ dữ liệu UCI qua ucimlrepo, lưu cache pickle."""
    path = CACHE / f"uci_{uci_id}.pkl"
    if not path.exists():
        from ucimlrepo import fetch_ucirepo
        CACHE.mkdir(parents=True, exist_ok=True)
        d = fetch_ucirepo(id=uci_id)
        pd.to_pickle((d.data.features, d.data.targets), path)
    X, y = pd.read_pickle(path)
    return X.copy(), y.iloc[:, 0].copy()


def _finish(X, y):
    """Bỏ cột không phải số (biến phân loại) và các dòng thiếu giá trị (bài báo, Mục 4.4)."""
    X = X.select_dtypes(include=[np.number])
    keep = X.notna().all(axis=1)
    return X[keep].reset_index(drop=True), y[keep].astype(int).reset_index(drop=True)


def breast_wisconsin_diagnostic():
    X, y = _uci(17)
    return _finish(X, (y == "M").astype(int))            # M = ác tính


def breast_wisconsin_prognostic():
    X, y = _uci(16)
    # GIẢ ĐỊNH: bỏ cột lymph_node_status (chứa giá trị thiếu) thay vì bỏ dòng, và bỏ 'Time'
    # (thời gian tái phát -> rò rỉ nhãn). Cho ra 31 đặc trưng và giữ đủ 47 ca tái phát.
    X = X.drop(columns=["lymph_node_status", "Time"])
    return _finish(X, (y == "R").astype(int))            # R = tái phát


def breast_coimbra():
    X, y = _uci(451)
    return _finish(X, (y == 2).astype(int))              # 2 = bệnh nhân, 1 = khỏe mạnh


def arcene():
    base = RAW / "arcene"
    Xtr = pd.read_csv(base / "ARCENE" / "arcene_train.data", sep=r"\s+", header=None)
    ytr = pd.read_csv(base / "ARCENE" / "arcene_train.labels", header=None)[0]
    Xva = pd.read_csv(base / "ARCENE" / "arcene_valid.data", sep=r"\s+", header=None)
    yva = pd.read_csv(base / "arcene_valid.labels", header=None)[0]
    X = pd.concat([Xtr, Xva], ignore_index=True)        # tập test không có nhãn -> bỏ
    y = pd.concat([ytr, yva], ignore_index=True)
    return _finish(X, (y == 1).astype(int))              # 1 = ung thư (88/200)


def pima_diabetes():
    data, _ = arff.loadarff(RAW / "pima.arff")
    df = pd.DataFrame(data)
    y = (df.pop("class").str.decode("utf-8") == "tested_positive").astype(int)
    return _finish(df.astype(float), y)


def hepatitis_c():
    X, y = _uci(571)
    # GIẢ ĐỊNH: mọi nhãn khác '0=Blood Donor' là dương (gồm cả 7 'suspect blood donor').
    # Cách này cho 63 ca dương sau khi bỏ dòng thiếu, khớp số thiểu số của Bảng 1 (6/15/31).
    return _finish(X, (y.astype(str) != "0=Blood Donor").astype(int))


def parkinsons():
    df = pd.read_csv(RAW / "parkinsons" / "pd_speech_features.csv", header=1)
    y = df.pop("class")
    df = df.drop(columns=["id", "gender"])               # id + biến phân loại -> 752 đặc trưng
    return _finish(df, (y == 1).astype(int))             # 1 = Parkinson (564), 0 = khỏe (192)


def indian_liver():
    X, y = _uci(225)
    X = X.drop(columns=["Gender"])                       # như notebook demo của tác giả
    return _finish(X, (y == 1).astype(int))              # Selector 1 = bệnh nhân gan


BASE = {
    "breast_wisconsin_diag": breast_wisconsin_diagnostic,
    "breast_wisconsin_prog": breast_wisconsin_prognostic,
    "breast_coimbra": breast_coimbra,
    "arcene": arcene,
    "pima": pima_diabetes,
    "hepatitis_c": hepatitis_c,
    "parkinsons": parkinsons,
    "indian_liver": indian_liver,
}

# (bộ dữ liệu gốc, tỉ lệ lớp dương giữ lại) -> 24 bài toán của Bảng 1.
CONFIGS = (
    [(n, p) for n in ["breast_wisconsin_diag", "breast_wisconsin_prog", "breast_coimbra",
                      "pima", "hepatitis_c", "arcene"] for p in (0.10, 0.25, 0.50)]
    + [(n, p) for n in ["parkinsons", "indian_liver"] for p in (0.05, 0.10, 0.15)]
)

_cache = {}


def make_imbalanced(X, y, percentage, seed):
    """Giữ mọi mẫu âm + int(percentage * n_dương) mẫu dương chọn ngẫu nhiên (logic notebook demo)."""
    n_keep = int(percentage * (y == 1).sum())
    pos_idx = y[y == 1].sample(n_keep, random_state=seed).index
    idx = np.sort(np.concatenate([y[y == 0].index.values, pos_idx.values]))
    return X.loc[idx].to_numpy(dtype=float), y.loc[idx].to_numpy()


def load(name, percentage, seed):
    if name not in _cache:
        _cache[name] = BASE[name]()
    X, y = _cache[name]
    return make_imbalanced(X, y, percentage, seed)


if __name__ == "__main__":
    print(f"{'bài toán':<28}{'mẫu':>6}{'thiểu số':>10}{'đặc trưng':>11}{'IR':>8}")
    for name, p in CONFIGS:
        X, y = load(name, p, seed=0)
        n_min = int(y.sum())
        print(f"{name + f' {int(p * 100)}%':<28}{len(y):>6}{n_min:>10}{X.shape[1]:>11}"
              f"{(len(y) - n_min) / n_min:>8.2f}")
