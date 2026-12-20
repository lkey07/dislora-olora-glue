"""In bảng so sánh: bài báo, DisLoRA, OLoRA (trung bình ± độ lệch chuẩn qua các seed).

python compare.py           # từ các lượt bạn vừa chạy trong results/
python compare.py --nhom    # từ điểm từng seed của nhóm trong ket_qua/, không cần GPU
"""
import argparse
import csv
import glob
import json
import os
from statistics import mean, stdev

from scipy.stats import ttest_ind

parser = argparse.ArgumentParser()
HERE = os.path.dirname(os.path.abspath(__file__))
parser.add_argument("--out", default=os.path.join(HERE, "results"))
parser.add_argument("--nhom", action="store_true", help="Dùng kết quả của nhóm trong ket_qua/tung_seed.csv")
args = parser.parse_args()
# Bảng 1 của bài báo, DisLoRA r = 16
PAPER = {"sst2": ("SST-2", "Accuracy", "95.65 ± 0.42"), "mrpc": ("MRPC", "F1", "93.12 ± 0.57"),
         "qnli": ("QNLI", "Accuracy", "94.60 ± 0.25"), "rte": ("RTE", "Accuracy", "85.92 ± 1.53"),
         "stsb": ("STS-B", "Pearson", "89.73 ± 1.01")}


def scores(method, task):
    """Điểm ở epoch có validation loss nhỏ nhất, như code của tác giả DisLoRA."""
    if args.nhom:  # OLoRA: LR 3e-4, là LR dùng trong bảng kết quả
        with open(os.path.join(HERE, "ket_qua", "tung_seed.csv"), encoding="utf-8") as f:
            return [float(r[f"seed_{s}"]) for r in csv.DictReader(f) for s in range(42, 47)
                    if r["phuong_phap"].lower() == method and r["tap"] == PAPER[task][0] and (method == "dislora" or r["lr"] == "0.0003")]
    return [100 * json.load(open(f))["score_min_loss"] for f in sorted(glob.glob(os.path.join(args.out, method, task, "seed*.json")))]


def fmt(x):
    return "chưa chạy" if not x else f"{x[0]:.2f}" if len(x) == 1 else f"{mean(x):.2f} ± {stdev(x):.2f}"


print("| Tập | Độ đo | DisLoRA (bài báo) | DisLoRA (chạy lại) | OLoRA | DisLoRA − OLoRA | p (Welch) | Số seed |")
print("|---|---|---|---|---|---|---|---|")
for task, (name, metric, paper) in PAPER.items():
    d, o = scores("dislora", task), scores("olora", task)
    diff = f"{mean(d) - mean(o):+.2f}" if d and o else ""
    p = f"{ttest_ind(d, o, equal_var=False).pvalue:.3f}" if len(d) > 1 and len(o) > 1 else ""
    print(f"| {name} | {metric} | {paper} | {fmt(d)} | {fmt(o)} | {diff} | {p} | {len(d)} / {len(o)} |")
