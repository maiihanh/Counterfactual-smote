"""Nested CV: siêu tham số được chọn CHỈ từ tập huấn luyện của từng outer fold.

Outer: cùng 5 fold, cùng seed với run_experiment.py. Inner: StratifiedKFold(3) tạo từ tập huấn luyện outer.
Mỗi (outer fold, phương pháp, bộ phân loại) được chấm theo ba cách. Mỗi cách tự chọn cấu hình bằng đúng tiêu
chí của nó trên inner fold, huấn luyện lại trên toàn bộ tập huấn luyện outer, rồi chấm MỘT lần trên outer test:
  * f1       : ngưỡng mặc định của predict(); chọn theo F1 inner trung bình.
  * f1_tuned : ngưỡng được chỉnh; chọn cặp (cấu hình, ngưỡng) có F1 cao nhất trên xác suất out-of-fold gộp.
  * pr_auc   : average precision, không phụ thuộc ngưỡng; chọn theo average precision inner trung bình.
Hòa -> cấu hình đứng trước trong lưới. Ngưỡng được chỉnh cho MỌI phương pháp, kể cả "None".
MinMaxScaler luôn chỉ fit trên phần huấn luyện tương ứng.

CaRTO được chạy riêng với từng cấu trúc trong causal_structures.py; cấu trúc không được chọn theo điểm.
`Flip placebo` sao chép ngẫu nhiên mẫu đa số rồi gán nhãn dương: không có thông tin gì về lớp thiểu số.

    python reproduction/nested_cv.py                      # CaRTO + phương pháp lưới nhỏ
    python reproduction/nested_cv.py --cf                 # chỉ Counterfactual SMOTE (72 cấu hình, lâu)
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import run_experiment as R   # đặt biến môi trường luồng và sys.path trước khi nạp numpy
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

import datasets
from carto import CaRTO
from causal_structures import STRUCTURES

OUT = R.ROOT / "results" / "nested"
RATIOS = R.grid(ratio=[0.3, 0.6, 1.0])
BASELINES = ["None", "Random oversampling", "Random undersampling", "SMOTE", "ADASYN",
             "Borderline SMOTE 1", "Borderline SMOTE 2"]
CF = "Counterfactual SMOTE"


class CartoOrdered:
    """Đưa cột về thứ tự [nguyên nhân | hệ quả], chạy CaRTO, rồi trả cột về thứ tự ban đầu."""
    def __init__(self, columns, structure, **kw):
        causes, effects = structure
        assert sorted(causes + effects) == sorted(columns)
        self.perm = [columns.index(c) for c in causes + effects]
        self.model = CaRTO(len(causes), robust=False, **kw)

    def fit_resample(self, X, y):
        Xr, yr = self.model.fit_resample(X[:, self.perm], y)
        return Xr[:, np.argsort(self.perm)], yr


class FlipPlacebo:
    def __init__(self, ratio, random_state):
        self.ratio, self.seed = ratio, random_state

    def fit_resample(self, X, y):
        maj = X[y == 0]
        n = max(0, int(self.ratio * len(maj)) - int(y.sum()))
        Z = maj[np.random.RandomState(self.seed).choice(len(maj), n)]
        return np.vstack([X, Z]), np.concatenate([y, np.ones(n, int)])


def methods_for(name, columns, cf):
    if cf:
        return {CF: R.METHODS[CF]}
    out = {m: R.METHODS[m] for m in BASELINES}
    for s, struct in STRUCTURES[name].items():
        out[f"CaRTO[{s}]"] = (lambda seed, _s=struct, **p: CartoOrdered(columns, _s, random_state=seed, **p), RATIOS)
    out["Flip placebo"] = (lambda seed, **p: FlipPlacebo(random_state=seed, **p), RATIOS)
    return out


def resample(factory, seed, cfg, X, y):
    if factory is None:
        return X, y, 0
    try:
        Xr, yr = factory(seed, **cfg).fit_resample(X, y)
        return Xr, yr, 0
    except MemoryError:
        raise
    except Exception:
        return X, y, 1       # như run_experiment.py: cấu hình không hợp lệ -> dữ liệu gốc


def scaled(X, tr, te):
    sc = MinMaxScaler().fit(X[tr])
    return sc.transform(X[tr]), sc.transform(X[te])


def nn_dist(ref, Q):
    return NearestNeighbors(n_neighbors=1).fit(ref).kneighbors(Q)[0].ravel()


def best_threshold(y, p):
    """Ngưỡng t (dự đoán dương khi p >= t) có F1 cao nhất; hòa -> gần 0.5 nhất. Trả về (t, F1)."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=prec + rec > 0)
    # điểm giữa hai giá trị xác suất liền kề cho cùng dự đoán trên inner nhưng ít nhạy hơn khi áp sang outer
    u = np.unique(p)
    k = np.searchsorted(u, thr)
    mid = np.where(k > 0, (u[k] + u[np.maximum(k - 1, 0)]) / 2, u[k])
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    j = best[np.argmin(np.abs(mid[best] - 0.5))]
    return float(mid[j]), float(f1[j])


def closeness(Xtr, ytr, Q):
    """% điểm Q gần lớp đa số hơn lớp thiểu số, và khoảng cách trung vị tới mẫu đa số gần nhất
    chia cho khoảng cách láng giềng gần nhất điển hình trong lớp đa số (gần 0 = bản sao mẫu đa số)."""
    maj, mino = Xtr[ytr == 0], Xtr[ytr == 1]
    typical = np.median(NearestNeighbors(n_neighbors=2).fit(maj).kneighbors(maj)[0][:, 1])
    dm = nn_dist(maj, Q)
    return 100 * np.mean(dm < nn_dist(mino, Q)), np.median(dm) / typical


def run_fold(name, pct, seed, fold, cf, out_dir):
    tag = f"{name}_{int(round(pct * 100))}_seed{seed}_fold{fold}"
    out = out_dir / f"{tag}.csv"
    if out.exists():
        return tag, None
    warnings.filterwarnings("ignore")
    t0 = time.time()
    X, y = datasets.load(name, pct, seed)
    columns = list(datasets._cache[name][0].columns)
    tr, te = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))[fold]
    Xo, yo = X[tr], y[tr]
    inner = [(yo[a], yo[b], b, *scaled(Xo, a, b))
             for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(Xo, yo)]
    Xtr, Xte = scaled(X, tr, te)
    base = dict(dataset=name, pct=pct, seed=seed, fold=fold)
    rows, diag = [], []
    if not cf:
        # Mốc tham chiếu: mẫu dương THẬT trong outer test cũng có thể gần lớp đa số hơn.
        c, r = closeness(Xtr, yo, Xte[y[te] == 1])
        diag.append(dict(base, method="Real held-out positives", closer_maj=c, rel_dist=r, n=int(y[te].sum())))
    for method, (factory, configs) in methods_for(name, columns, cf).items():
        names = list(R.classifiers(seed))
        score = {c: np.zeros(len(configs)) for c in names}
        ap = {c: np.zeros(len(configs)) for c in names}
        oof = {c: np.full((len(configs), len(yo)), np.nan) for c in names}
        for i, cfg in enumerate(configs):
            for ya, yb, b, Xa, Xb in inner:
                Xr, yr, _ = resample(factory, seed, cfg, Xa, ya)
                for cname, clf in R.classifiers(seed).items():
                    clf.fit(Xr, yr)
                    score[cname][i] += f1_score(yb, clf.predict(Xb), zero_division=0) / len(inner)
                    p = clf.predict_proba(Xb)[:, 1]
                    ap[cname][i] += average_precision_score(yb, p) / len(inner)
                    oof[cname][i, b] = p
        refit, fitted = {}, {}

        def final(cname, i):
            """Mô hình huấn luyện lại trên toàn bộ outer-train với cấu hình i -> (dự đoán, xác suất) trên outer test."""
            if i not in refit:
                refit[i] = resample(factory, seed, configs[i], Xtr, yo)
            if (cname, i) not in fitted:
                clf = R.classifiers(seed)[cname].fit(*refit[i][:2])
                fitted[cname, i] = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
            return fitted[cname, i]

        yte = y[te]
        for cname in names:
            i = int(np.argmax(np.round(score[cname], 12)))
            pred = final(cname, i)[0]
            tuned = [best_threshold(yo, q) for q in oof[cname]]
            it = int(np.argmax(np.round([f for _, f in tuned], 12)))
            thr = tuned[it][0]
            pred_t = (final(cname, it)[1] >= thr).astype(int)
            ia = int(np.argmax(np.round(ap[cname], 12)))
            rows.append(dict(base, method=method, classifier=cname, prevalence=yte.mean(),
                             config=repr(configs[i]), inner_f1=score[cname][i],
                             f1=f1_score(yte, pred, zero_division=0),
                             precision=precision_score(yte, pred, zero_division=0),
                             recall=recall_score(yte, pred, zero_division=0),
                             config_tuned=repr(configs[it]), threshold=thr, inner_f1_tuned=tuned[it][1],
                             f1_tuned=f1_score(yte, pred_t, zero_division=0),
                             precision_tuned=precision_score(yte, pred_t, zero_division=0),
                             recall_tuned=recall_score(yte, pred_t, zero_division=0),
                             config_ap=repr(configs[ia]), pr_auc=average_precision_score(yte, final(cname, ia)[1]),
                             n_synth=len(refit[i][1]) - len(yo), failed=refit[i][2]))
        # Mức gần lớp đa số: cùng cấu hình cuối lưới cho CaRTO (ratio=1.0), cấu hình đầu cho phương pháp khác.
        if method not in ("None", "Random undersampling", "Random oversampling"):
            cfg = configs[-1] if method.startswith(("CaRTO", "Flip")) else configs[0]
            Xr, yr, failed = resample(factory, seed, cfg, Xtr, yo)
            S = Xr[len(yo):]
            if len(S) and not failed:
                c, r = closeness(Xtr, yo, S)
                diag.append(dict(base, method=method, closer_maj=c, rel_dist=r, n=len(S)))
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diag).to_csv(out_dir / f"{tag}.diag", index=False)
    tmp = out.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(out)
    return tag, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cf", action="store_true", help="chỉ chạy Counterfactual SMOTE")
    ap.add_argument("--datasets", nargs="*", default=list(STRUCTURES))
    ap.add_argument("--n-jobs", type=int, default=9)
    args = ap.parse_args()
    out_dir = OUT / ("cf_smote_proba" if args.cf else "main_proba")
    tasks = [(n, p, s, f) for n, p in datasets.CONFIGS if n in args.datasets for s in range(3) for f in range(5)]
    print(f"{len(tasks)} outer fold, {args.n_jobs} worker -> {out_dir}", flush=True)
    t0 = time.time()
    jobs = (delayed(run_fold)(*t, args.cf, out_dir) for t in tasks)
    for i, (tag, secs) in enumerate(Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(jobs), 1):
        print(f"[{i}/{len(tasks)}] {tag} {'da co' if secs is None else f'{secs:.0f}s'} (tong {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
