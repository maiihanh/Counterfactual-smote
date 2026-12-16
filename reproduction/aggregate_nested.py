"""Tổng hợp nested_cv.py -> results/nested/summary.md + table_<bộ dữ liệu>.csv.

Mọi bảng đều tách theo bộ dữ liệu: cùng tên cấu trúc (raw, placebo_swap...) ở hai bộ là hai cấu trúc khác nhau.
Mỗi bộ chỉ có 3 bài toán dùng chung mẫu, nên chỉ báo cáo chênh lệch và dao động theo seed, KHÔNG báo cáo p-value
và KHÔNG kết luận "tương đương" hay "có ý nghĩa".
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "nested"
CF = "Counterfactual SMOTE"
FOLD = ["dataset", "pct", "seed", "fold"]


def load(pattern):
    # file .diag rỗng: phương pháp không sinh mẫu nào ở outer fold đó nên không đo được khoảng cách
    files = [f for f in sorted(RES.glob(pattern)) if f.stat().st_size > 5]
    # keep_default_na=False: phương pháp tên "None" không bị đọc thành NaN
    return pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True) if files else None


def n_folds(d):
    return 0 if d is None else d.groupby(FOLD).ngroups


def md(t, fmt=".3f"):
    return t.to_markdown(floatfmt=fmt)


def main():
    df = load("main_proba/*.csv")
    if df is None:
        sys.exit("Chưa có results/nested/main_proba (chạy nested_cv.py)")
    lines = ["# Nested CV trên pima và indian_liver", "",
             f"{n_folds(df)}/90 outer fold. Cấu hình và ngưỡng chỉ được chọn từ inner fold (3 fold) của tập huấn luyện outer.",
             "Các cấu trúc CaRTO CHƯA được chuyên gia xác nhận (reproduction/CAUSAL_STRUCTURES.md); chỉ `placebo_swap` cố ý sai.", "",
             "- **F1@0.5**: ngưỡng mặc định. **F1 chỉnh ngưỡng**: ngưỡng chọn ở inner fold, áp dụng cho mọi phương pháp.",
             "- **PR-AUC**: average precision, không phụ thuộc ngưỡng; mốc ngẫu nhiên = tỉ lệ dương.", ""]
    cf, diag = load("cf_smote_proba/*.csv"), load("main_proba/*.diag")
    if n_folds(cf) == 90:
        df = pd.concat([df, cf], ignore_index=True)
        diag = pd.concat([diag, load("cf_smote_proba/*.diag")], ignore_index=True)
    else:
        old = load("cf_smote/*.csv")
        if n_folds(old) == 90:
            df = pd.concat([df, old], ignore_index=True)
            diag = pd.concat([diag, load("cf_smote/*.diag")], ignore_index=True)
            lines += [f"> {CF}: mới có F1@0.5; chỉnh ngưỡng và PR-AUC đang chạy ({n_folds(cf)}/90).", ""]
        else:
            lines += [f"> {CF} chưa đủ 90 outer fold nên chưa được đưa vào bảng.", ""]
    df["task"] = df.dataset + "_" + (df.pct * 100).round().astype(int).astype(str)
    metrics = {"f1": "F1@0.5", "f1_tuned": "F1 chỉnh ngưỡng", "pr_auc": "PR-AUC"}

    for name, d in df.groupby("dataset"):
        # trung bình trong từng bài toán trước, rồi trung bình 3 bài toán
        per_task = d.groupby(["task", "method"])[[*metrics, "precision", "recall", "precision_tuned", "recall_tuned"]].mean()
        tab = per_task.groupby("method").mean().rename(columns=metrics)
        q = diag[diag.dataset == name].groupby("method")[["closer_maj", "rel_dist"]].mean()
        q.columns = ["% gần đa số (1-NN)", "k/c đa số tương đối"]
        tab = tab.join(q, how="outer").sort_values("F1 chỉnh ngưỡng", ascending=False)
        tab.to_csv(RES / f"table_{name}.csv")
        prev = d.groupby("task").prevalence.mean()
        lines += [f"## {name}", "", "Tỉ lệ dương (mốc PR-AUC): " + ", ".join(f"{t} = {v:.3f}" for t, v in prev.items()), "", md(tab), ""]

        for col, label in metrics.items():
            f = d.groupby(["task", "method"])[col].mean().unstack("method")
            s = d.groupby(["seed", "method"])[col].mean().unstack("method")
            t = pd.DataFrame({f"{label}": f.mean()})
            for ref in ("None", "SMOTE"):
                x, xs = f.sub(f[ref], axis=0), s.sub(s[ref], axis=0)
                t[f"− {ref}"] = x.mean()
                t[f"− {ref}: bài toán > 0"] = [f"{(x[c] > 0).sum()}/{x[c].notna().sum()}" for c in x]
                t[f"− {ref}: từng seed"] = [" / ".join(f"{v:+.3f}" for v in xs[c]) for c in x]
            lines += [f"### {label}: chênh lệch so với None và SMOTE", "", md(t.sort_values(label, ascending=False)), ""]

        f = d.groupby(["task", "method"])[["f1", "f1_tuned"]].mean()
        none_tuned = f.f1_tuned.unstack("method")["None"]
        x = f.f1.unstack("method").sub(none_tuned, axis=0)
        t = pd.DataFrame({"F1@0.5 − (None chỉnh ngưỡng)": x.mean(), "bài toán > 0": [f"{(x[c] > 0).sum()}/3" for c in x]})
        lines += ["### Resample ở ngưỡng 0.5 so với chỉ chỉnh ngưỡng, không resample", "",
                  md(t.sort_values(t.columns[0], ascending=False), "+.3f"), ""]
        for col, label in metrics.items():
            by = d.groupby(["method", "classifier"])[col].mean().unstack()
            lines += [f"{label} theo bộ phân loại:", "", md(by.loc[[m for m in tab.index if m in by.index]]), ""]
    (RES / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
