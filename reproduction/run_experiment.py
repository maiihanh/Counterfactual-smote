"""Tái hiện quy trình thí nghiệm của Almeida & Bacao (2025), Mục 4.

Repo của tác giả chỉ có lớp CounterfactualSMOTE và notebook demo, nên script này dựng lại benchmark:

  * 24 bài toán mất cân bằng (Bảng 1), mỗi bài lặp với 3 seed (seed điều khiển việc giảm mẫu
    lớp dương, phép chia CV và mọi random_state).
  * 5-fold stratified CV; MinMaxScaler fit trên fold huấn luyện.
  * 9 phương pháp xử lý mất cân bằng x lưới siêu tham số Bảng 2 x 7 bộ phân loại.
  * Mọi tổ hợp (phương pháp, cấu hình, bộ phân loại) được chấm F1 trên mọi fold; kết quả thô ghi vào
    results/raw/<bài toán>_<pct>_seed<k>.csv (mỗi task một file -> chạy tiếp được nếu bị ngắt).

Việc chọn siêu tham số được làm sau, trong aggregate.py.

Ví dụ:
    python reproduction/run_experiment.py                      # toàn bộ, các phương pháp của bài báo
    python reproduction/run_experiment.py --datasets pima --seeds 0
    python reproduction/run_experiment.py --methods "Counterfactual SMOTE (fixed)" --out results/raw_fixed
"""
import argparse
import itertools
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import ADASYN, SMOTE, BorderlineSMOTE, KMeansSMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "original_repo"))   # code gốc của tác giả
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT.parent / "carto"))
from Counterfactual_SMOTE import CounterfactualSMOTE  # noqa: E402
from cf_smote_fixed import CounterfactualSMOTEFixed  # noqa: E402
from carto import CaRTO  # noqa: E402
import datasets  # noqa: E402

OUT = ROOT / "results" / "raw"


def grid(**params):
    return [dict(zip(params, vals)) for vals in itertools.product(*params.values())]


CF_GRID = grid(k_neighbors=[2, 3, 5], strategy=["strict", "flexible"],
               opt_steps=[3, 5, 10], n_iter=[3, 5, 10, 15])

# Lưới siêu tham số theo Bảng 2: tên -> (hàm tạo(seed, **cfg) hoặc None, danh sách cấu hình)
METHODS = {
    "None": (None, [{}]),
    "Random undersampling": (lambda s, **p: RandomUnderSampler(random_state=s, **p), [{}]),
    "Random oversampling": (lambda s, **p: RandomOverSampler(random_state=s, **p), [{}]),
    "SMOTE": (lambda s, **p: SMOTE(random_state=s, **p), grid(k_neighbors=[2, 3, 5])),
    "ADASYN": (lambda s, **p: ADASYN(random_state=s, **p), grid(n_neighbors=[2, 3, 5])),
    "Borderline SMOTE 1": (lambda s, **p: BorderlineSMOTE(kind="borderline-1", random_state=s, **p),
                           grid(k_neighbors=[2, 3, 5], m_neighbors=[5, 10, 15])),
    "Borderline SMOTE 2": (lambda s, **p: BorderlineSMOTE(kind="borderline-2", random_state=s, **p),
                           grid(k_neighbors=[2, 3, 5], m_neighbors=[5, 10, 15])),
    "K-means SMOTE": (lambda s, **p: KMeansSMOTE(random_state=s, k_neighbors=p["k_neighbors"],
                                                 kmeans_estimator=p["n_clusters"],
                                                 cluster_balance_threshold=p["cluster_balance_threshold"],
                                                 density_exponent=p["density_exponent"]),
                      grid(k_neighbors=[2, 3, 5], n_clusters=[2, 50, 100],
                           cluster_balance_threshold=[1, "auto"], density_exponent=[0, 1, "auto"])),
    "Counterfactual SMOTE": (lambda s, **p: CounterfactualSMOTE(random_state=s, **p), CF_GRID),
    # Không thuộc bài báo: cùng phương pháp nhưng đã sửa lỗi tìm kiếm nhị phân.
    "Counterfactual SMOTE (fixed)": (lambda s, **p: CounterfactualSMOTEFixed(random_state=s, **p), CF_GRID),
    # Không thuộc bài báo: nguyên mẫu CaRTO, không khai báo cột nguyên nhân (n_cause=0), tắt bước robust.
    "CaRTO": (lambda s, **p: CaRTO(0, robust=False, random_state=s, **p), grid(ratio=[0.3, 0.6, 1.0])),
}
PAPER_METHODS = [m for m in METHODS if m not in ("Counterfactual SMOTE (fixed)", "CaRTO")]


def classifiers(seed):
    # Bài báo không nêu siêu tham số bộ phân loại -> dùng mặc định của thư viện.
    return {
        "LR": LogisticRegression(max_iter=1000),
        "DT": DecisionTreeClassifier(random_state=seed),
        "XGBoost": XGBClassifier(random_state=seed, n_jobs=1, verbosity=0),
        "RF": RandomForestClassifier(random_state=seed, n_jobs=1),
        "KNN": KNeighborsClassifier(),
        "GNB": GaussianNB(),
        "MLP": MLPClassifier(random_state=seed),
    }


def run_task(name, pct, seed, methods, out_dir):
    out = Path(out_dir) / f"{name}_{int(round(pct * 100))}_seed{seed}.csv"
    if out.exists():
        return out.name, None
    warnings.filterwarnings("ignore")
    t0 = time.time()
    X, y = datasets.load(name, pct, seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows = []
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        scaler = MinMaxScaler().fit(X[tr])
        Xtr, Xte, ytr, yte = scaler.transform(X[tr]), scaler.transform(X[te]), y[tr], y[te]
        for method in methods:
            factory, configs = METHODS[method]
            for cfg_id, cfg in enumerate(configs):
                failed = 0
                try:
                    Xr, yr = (Xtr, ytr) if factory is None else factory(seed, **cfg).fit_resample(Xtr, ytr)
                    if len(np.unique(yr)) < 2:
                        raise ValueError("chỉ còn một lớp sau khi resample")
                except Exception:
                    # Cấu hình không hợp lệ ở fold này (vd. k_neighbors >= số mẫu thiểu số, K-means
                    # không tìm được cụm): dùng lại dữ liệu huấn luyện chưa resample.
                    Xr, yr, failed = Xtr, ytr, 1
                for clf_name, clf in classifiers(seed).items():
                    try:
                        pred = clf.fit(Xr, yr).predict(Xte)
                    except Exception:
                        pred = np.zeros_like(yte)
                    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
                    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
                    rows.append(dict(dataset=name, pct=pct, seed=seed, fold=fold, method=method,
                                     config_id=cfg_id, config=repr(cfg), classifier=clf_name, f1=f1,
                                     tp=tp, fp=fp, fn=fn, tn=tn, failed=failed,
                                     n_synth=len(yr) - len(ytr)))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(out)
    return out.name, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--datasets", nargs="*", help="tập con tên bộ dữ liệu gốc")
    ap.add_argument("--pcts", type=float, nargs="*", help="tập con tỉ lệ (vd. 0.1)")
    ap.add_argument("--methods", nargs="*", default=PAPER_METHODS)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    tasks = [(n, p, s) for (n, p) in datasets.CONFIGS for s in args.seeds
             if (not args.datasets or n in args.datasets)
             and (not args.pcts or any(abs(p - q) < 1e-9 for q in args.pcts))]
    # Chạy các bài toán nặng (Arcene 10k đặc trưng, Parkinson 752) trước để không bị kẹt ở cuối hàng đợi.
    tasks.sort(key=lambda t: t[0] not in ("arcene", "parkinsons"))
    print(f"{len(tasks)} task, {args.n_jobs} worker", flush=True)
    t0 = time.time()
    jobs = (delayed(run_task)(n, p, s, args.methods, args.out) for n, p, s in tasks)
    for i, (fname, secs) in enumerate(Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(jobs), 1):
        status = "đã có" if secs is None else f"{secs:.0f}s"
        print(f"[{i}/{len(tasks)}] {fname} {status} (tổng {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
