"""Chạy toàn bộ thực nghiệm. Lượt đã có file kết quả thì bỏ qua, nên bị ngắt chỉ cần chạy lại đúng lệnh cũ.

python run_all.py dislora            # tái hiện DisLoRA: 5 tập x 5 seed
python run_all.py olora              # OLoRA: dò LR, rồi 5 tập x 5 seed với LR đã chọn
python run_all.py olora --lr 3e-4    # OLoRA: bỏ qua bước dò, dùng luôn LR nhóm đã chọn
Thêm --thu để chạy thử 30 bước mỗi tập, không lưu kết quả.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ("rte", "mrpc", "stsb", "sst2", "qnli")  # tập nhỏ trước
SEEDS = (42, 43, 44, 45, 46)
LRS, PROBE_SEEDS = (1e-4, 3e-4, 1e-3, 3e-3), (42, 43, 44)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("method", choices=("dislora", "olora"))
parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
parser.add_argument("--lr", type=float, help="Chỉ cho OLoRA: dùng LR này, không dò")
parser.add_argument("--jobs", type=int, default=1, help="Số lượt chạy cùng lúc trên GPU (nhóm dùng 3 trên L4 24 GB)")
parser.add_argument("--out", default=os.path.join(HERE, "results"))
parser.add_argument("--thu", action="store_true", help="Chạy thử 30 bước mỗi tập")
args = parser.parse_args()
if args.lr and args.method == "dislora":
    parser.error("--lr chỉ dùng cho olora. DisLoRA dùng LR trong Bảng 4 của bài báo.")
script = os.path.join(HERE, f"run_{args.method}.py")
logs = os.path.join(args.out, "logs")
os.makedirs(logs, exist_ok=True)


def run_all(jobs):
    """jobs: danh sách (tên lượt, tập, file kết quả, tham số)."""
    todo = [j for j in jobs if not os.path.exists(j[2])]
    print(f"Đã xong {len(jobs) - len(todo)}/{len(jobs)}, còn {len(todo)} lượt", flush=True)

    def run(job):
        with open(os.path.join(logs, job[0] + ".log"), "w", encoding="utf-8") as f:
            return job, subprocess.run([sys.executable, script, *job[3]], stdout=f, stderr=subprocess.STDOUT,
                                       env={**os.environ, "PYTHONUTF8": "1"}).returncode

    start, done, errors = time.time(), 0, []
    for task in args.tasks:
        # QNLI tốn khoảng 7 GB mỗi lượt: 3 lượt cùng lúc thì hết bộ nhớ trên L4.
        with ThreadPoolExecutor(min(args.jobs, 2) if task == "qnli" else args.jobs) as pool:
            for future in as_completed([pool.submit(run, j) for j in todo if j[1] == task]):
                (name, _, path, _), code = future.result()
                done += 1
                if code:
                    errors.append(name)
                    text = f"LỖI, xem {os.path.join(logs, name)}.log"
                elif args.thu:
                    text = "OK"
                else:
                    r = json.load(open(path))
                    text = f"{r['metric']} = {100 * r['score_min_loss']:.2f} ({r['minutes']} phút)"
                print(f"[{done}/{len(todo)}] {(time.time() - start) / 60:5.1f} phút · {name}: {text}", flush=True)
    if errors:
        sys.exit(f"Lượt bị lỗi: {errors}. Sửa xong thì chạy lại lệnh cũ.")


def choose_lr(task):
    """LR có điểm trung bình cao nhất trên 10% tập train tách riêng. Các LR kém dưới 1 điểm coi như ngang nhau,
    khi đó ưu tiên 3e-4 (LR của bài OLoRA), không có thì lấy LR nhỏ nhất."""
    score = {lr: 100 * mean(json.load(open(probe_path(task, lr, s)))["score_min_loss"] for s in PROBE_SEEDS) for lr in LRS}
    tie = [lr for lr in LRS if score[lr] > max(score.values()) - 1]
    lr = 3e-4 if 3e-4 in tie else min(tie)
    print(f"{task:5}" + " | ".join(f"{k:g}: {v:.2f}" for k, v in score.items()) + f" -> chọn {lr:g}")
    return lr


def probe_path(task, lr, seed):
    return os.path.join(args.out, "olora_do_lr", task, f"lr{lr:g}_seed{seed}.json")


if args.thu:
    extra = ["--lr", "3e-4"] if args.method == "olora" else []
    run_all([(f"thu_{args.method}_{t}", t, "", ["--task", t, "--seed", "42", "--max_steps", "30", *extra]) for t in args.tasks])
    sys.exit()

lr = {}
if args.method == "olora":
    if args.lr:
        lr = dict.fromkeys(args.tasks, args.lr)
    else:
        print("Dò LR: học trên 90% tập train (tối đa 10.000 câu), chấm trên 10% còn lại")
        run_all([(f"do_lr_{t}_{x:g}_{s}", t, probe_path(t, x, s),
                  ["--probe", "--task", t, "--seed", str(s), "--lr", str(x), "--out_dir", os.path.join(args.out, "olora_do_lr")])
                 for t in args.tasks for x in LRS for s in PROBE_SEEDS])
        lr = {t: choose_lr(t) for t in args.tasks}

print("Chạy chính thức: học trên 100% tập train, chấm trên validation")
out = os.path.join(args.out, args.method)
run_all([(f"{args.method}_{t}_{s}", t, os.path.join(out, t, f"seed{s}.json"),
          ["--task", t, "--seed", str(s), "--out_dir", out, *(["--lr", str(lr[t])] if lr else [])])
         for t in args.tasks for s in SEEDS])
