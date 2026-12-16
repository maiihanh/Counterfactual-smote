"""Tổng hợp kết quả thô thành các Bảng 3-7 của Almeida & Bacao (2025) và so sánh với bài báo.

Giao thức chọn siêu tham số (bài báo, Mục 4.4): "across each fold, each combination of the
oversampling/undersampling method, classifier, and set of hyperparameters is fitted to the train dataset
and evaluated on the test dataset, and the scores corresponding to the best combination of
hyperparameters are stored". Tức là ở MỖI fold lấy cấu hình có F1 cao nhất trên chính fold test đó,
rồi lấy trung bình 15 lần chạy (5 fold x 3 seed) cho mỗi bài toán. Đây là biến thể "paper".

Biến thể "fixed" (không thuộc bài báo, để đối chứng): mỗi (bài toán, seed, phương pháp, bộ phân loại)
chọn MỘT cấu hình có F1 trung bình 5 fold cao nhất, rồi dùng cấu hình đó cho cả 5 fold. Cách này vẫn
chọn trên dữ liệu test nhưng không được "chọn lại" ở từng fold, nên ít lợi thế hơn cho các phương pháp có
lưới siêu tham số lớn (Counterfactual SMOTE: 72 cấu hình; None/ROS/RUS: 1 cấu hình).

Thống kê (Demšar, 2006), theo từng bộ phân loại, trên 24 bài toán:
  * Bảng 4: hạng 1..9 theo F1 trung bình của từng bài toán (hạng trung bình nếu bằng nhau).
  * Bảng 5: kiểm định Friedman giữa 9 phương pháp.
  * Bảng 6: Wilcoxon signed-rank Counterfactual SMOTE với từng phương pháp, hiệu chỉnh Holm (8 phép).
    p = 9.5e-7 của bài báo = 8 x 2/2^24, tức Wilcoxon chính xác hai phía trên n = 24.
  * Bảng 7: tần suất mỗi giá trị siêu tham số của Counterfactual SMOTE thuộc cấu hình tốt nhất
    (nếu nhiều cấu hình cùng tốt nhất thì chia đều 1 phiếu cho chúng).

Chạy:  python reproduction/aggregate.py   ->  results/summary.md + results/tables/*.csv
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import datasets  # noqa: E402

RES = ROOT / "results"
TABLES = RES / "tables"
CLFS = ["LR", "DT", "XGBoost", "RF", "KNN", "GNB", "MLP"]
CF = "Counterfactual SMOTE"
CF_FIXED = "Counterfactual SMOTE (fixed)"
ORDER = [CF, "K-means SMOTE", "ADASYN", "Borderline SMOTE 1", "Borderline SMOTE 2",
         "Random oversampling", "Random undersampling", "SMOTE", "None"]
EXPECTED_TASKS = len(datasets.CONFIGS) * 3

# --- Số liệu bài báo (Bảng 3, 4, 7) ---------------------------------------------------------------
PAPER_T3 = pd.DataFrame([
    [0.615, 0.705, 0.648, 0.642, 0.617, 0.524, 0.647],
    [0.349, 0.564, 0.460, 0.521, 0.393, 0.435, 0.479],
    [0.522, 0.519, 0.546, 0.531, 0.499, 0.427, 0.540],
    [0.539, 0.587, 0.564, 0.562, 0.525, 0.462, 0.567],
    [0.544, 0.593, 0.571, 0.558, 0.512, 0.458, 0.571],
    [0.512, 0.421, 0.487, 0.464, 0.491, 0.426, 0.529],
    [0.482, 0.396, 0.434, 0.477, 0.445, 0.415, 0.471],
    [0.533, 0.529, 0.543, 0.547, 0.514, 0.442, 0.547],
    [0.344, 0.452, 0.449, 0.428, 0.376, 0.423, 0.405],
], index=ORDER, columns=CLFS)
PAPER_T4 = pd.DataFrame([
    [1.75, 1.48, 1.43, 1.57, 1.54, 1.74, 1.73],
    [5.21, 3.70, 4.53, 3.39, 5.11, 3.72, 4.04],
    [3.94, 4.59, 3.52, 3.95, 4.61, 4.14, 4.06],
    [3.13, 3.11, 2.82, 2.87, 3.27, 2.73, 3.01],
    [3.55, 3.59, 3.13, 3.26, 3.78, 3.69, 3.41],
    [4.25, 6.07, 4.77, 5.07, 4.54, 4.29, 4.40],
    [5.37, 6.81, 6.21, 5.91, 5.60, 5.11, 5.97],
    [3.42, 4.26, 3.52, 3.55, 3.89, 3.29, 3.68],
    [5.94, 5.94, 4.80, 5.45, 5.44, 3.98, 5.67],
], index=ORDER, columns=CLFS)
PAPER_T7 = {("k_neighbors", 2): 72.50, ("k_neighbors", 3): 17.46, ("k_neighbors", 5): 10.04,
            ("opt_steps", 3): 56.59, ("opt_steps", 5): 20.87, ("opt_steps", 10): 22.54,
            ("n_iter", 3): 48.89, ("n_iter", 5): 20.40, ("n_iter", 10): 16.11, ("n_iter", 15): 14.60,
            ("strategy", "flexible"): 65.91, ("strategy", "strict"): 34.09}


def load_raw(folder):
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        return None, 0
    # keep_default_na=False: nếu không pandas đọc tên phương pháp "None" thành NaN.
    df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)
    df["task"] = df["dataset"] + "_" + (df["pct"] * 100).round().astype(int).astype(str)
    return df, len(files)


def per_run_scores(df):
    """F1 của mỗi (task, seed, fold, method, classifier) theo hai giao thức chọn cấu hình."""
    keys = ["task", "seed", "method", "classifier"]
    paper = df.groupby(keys + ["fold"]).f1.max().rename("f1").reset_index()
    cfg_mean = df.groupby(keys + ["config_id"]).f1.mean().rename("f1").reset_index()
    fixed = cfg_mean.loc[cfg_mean.groupby(keys).f1.idxmax()]       # mean 5 fold của cấu hình tốt nhất
    return paper, fixed


def per_task(scores):
    """Trung bình mọi lần chạy (fold x seed) -> một số cho mỗi (task, method, classifier)."""
    return scores.groupby(["task", "method", "classifier"]).f1.mean().unstack("method")


def table3(tm):
    mean = tm.groupby(level="classifier").mean().T
    std = tm.groupby(level="classifier").std().T
    return mean.reindex(index=[m for m in ORDER if m in mean.index], columns=CLFS), \
        std.reindex(index=[m for m in ORDER if m in std.index], columns=CLFS)


def table4(tm):
    ranks = tm.rank(axis=1, ascending=False, method="average")
    return table3(ranks)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def stat_tests(tm, ref=CF):
    fried, wil = {}, {}
    others = [m for m in ORDER if m != ref and m in tm.columns]
    for clf in CLFS:
        sub = tm.xs(clf, level="classifier")[[ref] + others].dropna()
        fried[clf] = stats.friedmanchisquare(*[sub[m].values for m in sub.columns]).pvalue
        raw = []
        for m in others:
            d = sub[ref] - sub[m]
            raw.append(1.0 if np.allclose(d, 0) else stats.wilcoxon(sub[ref], sub[m]).pvalue)
        wil[clf] = dict(zip(others, holm(raw)))
    # Hướng của khác biệt: số bài toán CF thắng / hòa / thua
    wtl = {}
    for clf in CLFS:
        sub = tm.xs(clf, level="classifier")
        wtl[clf] = {m: f"{(sub[ref] > sub[m] + 1e-12).sum()}/{(abs(sub[ref] - sub[m]) <= 1e-12).sum()}/"
                       f"{(sub[ref] < sub[m] - 1e-12).sum()}" for m in others}
    return pd.Series(fried).reindex(CLFS), pd.DataFrame(wil).reindex(index=others, columns=CLFS), \
        pd.DataFrame(wtl).reindex(index=others, columns=CLFS)


def table7(df, method=CF):
    sub = df[df.method == method]
    best = sub.groupby(["task", "seed", "fold", "classifier"]).f1.transform("max")
    win = sub[np.isclose(sub.f1, best)].copy()
    win["w"] = 1.0 / win.groupby(["task", "seed", "fold", "classifier"]).f1.transform("size")
    cfgs = win.config.map(ast.literal_eval)
    out = {}
    for p in ["k_neighbors", "opt_steps", "n_iter", "strategy"]:
        vals = cfgs.map(lambda c: c[p])
        out.update({(p, v): 100 * w for v, w in (win.w.groupby(vals).sum() / win.w.sum()).items()})
    t = pd.Series(out).rename("ours (%)").to_frame()
    t["paper (%)"] = [PAPER_T7.get(k, np.nan) for k in t.index]
    return t


def fmt(mean, std, digits=3):
    return mean.apply(lambda c: c.map(lambda v: f"{v:.{digits}f}")) + " ± " + \
        std.apply(lambda c: c.map(lambda v: f"{v:.2f}"))


def md(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    df, n_files = load_raw(RES / "raw")
    if df is None:
        sys.exit("Chưa có kết quả trong results/raw")
    complete = df.groupby("task").seed.nunique()
    complete = complete[complete == 3].index
    df = df[df.task.isin(complete)]
    n_tasks = len(complete)

    lines = ["# Tái hiện Counterfactual SMOTE (Almeida & Bacao, 2025): kết quả", "",
             f"Đã có {n_files}/{EXPECTED_TASKS} file kết quả; {n_tasks}/24 bài toán đủ 3 seed được tổng hợp.",
             "Mọi trung bình ± độ lệch chuẩn tính trên các bài toán (mỗi bài toán = trung bình 5 fold × 3 seed).",
             ""]
    if n_tasks < 24:
        lines += ["> **Kết quả TẠM THỜI** — chưa đủ 24 bài toán.", ""]

    fail = df.groupby("method").failed.mean().reindex(ORDER) * 100
    lines += ["## Tỉ lệ cấu hình resample thất bại (rơi về dữ liệu gốc)", "",
              md(fail.rename("% (task×seed×fold×config)").to_frame(), ".1f"), ""]

    paper_runs, fixed_runs = per_run_scores(df)
    results = {}
    for label, runs in [("paper", paper_runs), ("fixed", fixed_runs)]:
        tm = per_task(runs)
        tm = tm[[m for m in ORDER if m in tm.columns]]
        t3m, t3s = table3(tm)
        t4m, t4s = table4(tm)
        fried, wil, wtl = stat_tests(tm)
        results[label] = (tm, t3m, t4m)
        tm.to_csv(TABLES / f"per_task_f1_{label}.csv")
        t3m.to_csv(TABLES / f"table3_mean_f1_{label}.csv")
        t4m.to_csv(TABLES / f"table4_mean_rank_{label}.csv")
        wil.to_csv(TABLES / f"table6_wilcoxon_holm_{label}.csv")

        title = ("Giao thức bài báo (chọn cấu hình tốt nhất ở từng fold)" if label == "paper"
                 else "Đối chứng: một cấu hình cố định cho cả 5 fold")
        lines += [f"## {title}", "", "### Bảng 3 — F1 trung bình", "", md(fmt(t3m, t3s)), ""]
        if label == "paper":
            lines += ["Chênh lệch so với bài báo (ours − paper):", "", md(t3m - PAPER_T3.loc[t3m.index]), ""]
        lines += ["### Bảng 4 — Hạng trung bình (1 = tốt nhất)", "", md(fmt(t4m, t4s, 2)), ""]
        if label == "paper":
            lines += ["Chênh lệch so với bài báo (ours − paper):", "", md(t4m - PAPER_T4.loc[t4m.index], ".2f"), ""]
        lines += ["### Bảng 5 — Friedman p-value", "", md(fried.rename("p").to_frame().T, ".2e"), "",
                  "### Bảng 6 — Wilcoxon (CF-SMOTE vs. phương pháp), p hiệu chỉnh Holm", "",
                  md(wil, ".2e"), "",
                  "Số bài toán CF-SMOTE thắng/hòa/thua:", "", wtl.to_markdown(), ""]

    t7 = table7(df)
    t7.to_csv(TABLES / "table7_cf_hyperparams.csv")
    lines += ["## Bảng 7 — Siêu tham số CF-SMOTE tốt nhất (giao thức bài báo)", "", md(t7, ".2f"), ""]

    # Tóm tắt: CF-SMOTE có đứng đầu ở mọi bộ phân loại không?
    lines += ["## Tóm tắt", ""]
    for label, (tm, t3m, t4m) in results.items():
        top_f1 = t3m.idxmax()
        top_rank = t4m.idxmin()
        gap = (t3m.loc[CF] - t3m.loc["SMOTE"]).mean()
        lines.append(f"- **{label}**: CF-SMOTE có F1 cao nhất ở {(top_f1 == CF).sum()}/7 bộ phân loại, "
                     f"hạng tốt nhất ở {(top_rank == CF).sum()}/7; F1 hơn SMOTE trung bình {gap:+.3f}.")
    lines.append(f"- Bài báo: CF-SMOTE đứng đầu 7/7; F1 hơn SMOTE trung bình "
                 f"{(PAPER_T3.loc[CF] - PAPER_T3.loc['SMOTE']).mean():+.3f}.")
    lines.append("")

    # Biến thể đã sửa lỗi tìm kiếm nhị phân (nếu đã chạy)
    dfx, nx = load_raw(RES / "raw_fixed")
    if dfx is not None:
        dfx = dfx[dfx.task.isin(complete)]
        both = pd.concat([df[df.method == CF], dfx])
        p_runs, f_runs = per_run_scores(both)
        lines += [f"## Counterfactual SMOTE gốc vs. đã sửa lỗi `_binary_search` ({nx} file)", ""]
        for label, runs in [("paper", p_runs), ("fixed", f_runs)]:
            tm = per_task(runs).dropna()
            m = tm.groupby(level="classifier").mean().T.reindex(columns=CLFS)
            lines += [f"Giao thức {label}, {tm.index.get_level_values('task').nunique()} bài toán:", "",
                      md(m), ""]
        n_s = both.groupby("method").n_synth.mean()
        lines += ["Số mẫu tổng hợp trung bình mỗi lần resample:", "", md(n_s.to_frame(), ".1f"), ""]

    (RES / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
