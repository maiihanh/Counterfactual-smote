"""Các cấu trúc nguyên nhân/hệ quả ỨNG VIÊN cho CaRTO trên pima và indian_liver.

CHƯA được chuyên gia xác nhận. Lý do của từng cột: reproduction/CAUSAL_STRUCTURES.md.
Các cấu trúc được cố định trước khi chạy và đều phải được báo cáo; không chọn cấu trúc theo điểm F1.

Mỗi cấu trúc = (cột nguyên nhân, cột hệ quả theo thứ tự giả định).
`placebo_swap` là cấu trúc DUY NHẤT cố ý sai: một số cột hệ quả bị khai báo thành nguyên nhân và ngược lại.
`D_A_effects_reversed` giữ nguyên nhóm nguyên nhân của A, chỉ đảo thứ tự các cột hệ quả (kiểm tra độ nhạy).
"""
STRUCTURES = {
    "pima": {
        "raw":          ([], ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age"]),
        "A_min_cause":  (["age", "preg", "pedi"], ["mass", "skin", "pres", "plas", "insu"]),
        "B_adiposity":  (["age", "preg", "pedi", "mass", "skin"], ["pres", "plas", "insu"]),
        "C_adip_pres":  (["age", "preg", "pedi", "mass", "skin", "pres"], ["plas", "insu"]),
        "D_A_effects_reversed": (["age", "preg", "pedi"], ["insu", "plas", "pres", "skin", "mass"]),
        "placebo_swap": (["plas", "insu"], ["pres", "skin", "mass", "pedi", "preg", "age"]),
    },
    "indian_liver": {
        "raw":          ([], ["Age", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"]),
        "A_bili_first": (["Age"], ["TB", "DB", "Alkphos", "Sgpt", "Sgot", "ALB", "TP", "A/G Ratio"]),
        "B_injury_first": (["Age"], ["Sgpt", "Sgot", "Alkphos", "TB", "DB", "ALB", "TP", "A/G Ratio"]),
        "C_synth_first": (["Age"], ["ALB", "TP", "A/G Ratio", "Sgpt", "Sgot", "Alkphos", "TB", "DB"]),
        "D_A_effects_reversed": (["Age"], ["A/G Ratio", "TP", "ALB", "Sgot", "Sgpt", "Alkphos", "DB", "TB"]),
        "placebo_swap": (["TB", "DB"], ["Alkphos", "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio", "Age"]),
    },
}
