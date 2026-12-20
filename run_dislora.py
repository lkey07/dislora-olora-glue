"""DisLoRA trên GLUE, viết lại từ GLUEBenchmark.py của repo chính thức (commit 78339da).

Phần phương pháp (Direc_LoRA/) giữ NGUYÊN của tác giả. Các chỗ phải sửa ở script train được đánh dấu [SỬA].
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "DisLoRA"))

import numpy as np
import torch
from datasets import load_dataset
from evaluate import load
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, EvalPrediction, set_seed,
)

from Direc_LoRA import Direc_config, Direc_Linear, Direc_Model, Direc_Trainer, Direc_TrainingArguments

MODEL = "microsoft/deberta-v3-base"
# Bảng 4 (learning rate, batch) và Bảng 1 (độ đo) của bài báo DisLoRA.
TASKS = {
    "mrpc": dict(lr=3e-3, batch=8, fields=("sentence1", "sentence2"), metric="f1"),
    "rte": dict(lr=3e-3, batch=8, fields=("sentence1", "sentence2"), metric="accuracy"),
    "stsb": dict(lr=3e-3, batch=8, fields=("sentence1", "sentence2"), metric="pearson"),
    "sst2": dict(lr=1e-3, batch=32, fields=("sentence",), metric="accuracy"),
    "qnli": dict(lr=3e-3, batch=32, fields=("question", "sentence"), metric="accuracy"),
}
EPOCHS = 4

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=TASKS, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--r", type=int, default=16)
parser.add_argument("--lora_alpha", type=int, default=24)
parser.add_argument("--tsd_select", choices=("paper", "repo"), default="paper",
                    help="paper: 8 hướng có delta LỚN nhất (Mục 3.2); repo: delta NHỎ nhất (mặc định trong code)")
parser.add_argument("--out_dir", default=os.path.join(HERE, "results", "dislora"))
parser.add_argument("--max_steps", type=int, default=-1, help="Chỉ dùng để chạy thử")
args = parser.parse_args()
task = TASKS[args.task]

# [SỬA] Repo cố định torch.manual_seed(42); ở đây đặt seed cho toàn bộ quá trình.
set_seed(args.seed)

if args.tsd_select == "paper":
    # [SỬA] Code gốc gọi topk(..., largest=False) khi prefer_small_sigma=True, ngược với bài báo.
    _change_rate = Direc_Linear.calculate_change_rate
    Direc_Linear.calculate_change_rate = lambda self, a, b, s=8, largest=True: _change_rate(self, a, b, s, True)

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1 if args.task == "stsb" else 2)
# [SỬA] Đưa lên GPU TRƯỚC khi gắn DisLoRA: Direc_Linear giữ U, S, Vh ở thiết bị lúc khởi tạo và cần chúng khi hết warmup.
model.to("cuda" if torch.cuda.is_available() else "cpu")
ds = load_dataset("nyu-mll/glue", args.task)


def process_fn(example):
    out = tokenizer(*(example[f] for f in task["fields"]), truncation=True, max_length=128)
    return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"], "labels": example["label"]}


# [SỬA] Repo đệm mọi câu tới 128 token. Ở đây chỉ đệm tới câu dài nhất trong batch: phần đệm bị mask nên
# đầu ra không đổi, mà chạy nhanh hơn nhiều trên SST-2 và QNLI. Vẫn cắt ở 128 token như Bảng 4.
train = ds["train"].map(process_fn, remove_columns=ds["train"].column_names, batched=True)
validation = ds["validation"].map(process_fn, remove_columns=ds["validation"].column_names, batched=True)

# [SỬA] Repo dùng len(transformed_ds) = 2 (số split) nên warmup = 0. Đúng ra là số mẫu train, như finetune.py.
warmup_steps = len(train) * EPOCHS // (task["batch"] * 3)
if args.max_steps > 0:  # chạy thử: vẫn phải đi qua bước chọn TSD
    warmup_steps = args.max_steps // 3
config = Direc_config(
    target_modules=["query_proj", "key_proj", "value_proj"],
    r=args.r, lora_alpha=args.lora_alpha, lora_dropout=0.1,
    warmup_steps=warmup_steps, s_tsd=8,
)
# [SỬA] Repo truyền ngược (config, model) và gọi my_init()/set_trainable() không tồn tại.
model = Direc_Model(model=model, config=config, adapter_name="default").model
# [SỬA] Mỗi bước train, DeBERTa gọi query_proj/key_proj 2 lần (token + vị trí tương đối), value_proj 1 lần.
# Bộ đếm trong Direc_Linear đếm số lần gọi, nên phải nhân đôi để mọi module cùng hết warmup ở 1/3 số bước.
for name, module in model.named_modules():
    if isinstance(module, Direc_Linear) and name.endswith(("query_proj", "key_proj")):
        module.warmup_steps = 2 * warmup_steps
# [SỬA] pooler và classifier được khởi tạo ngẫu nhiên nên phải được học.
for head in (model.pooler, model.classifier):
    head.requires_grad_(True)
# Hướng TSD (U_tsd, Vh_tsd) là phần đóng băng, không phải tham số học.
for name, p in model.named_parameters():
    if "Direc_Utsd" in name or "Direc_Vhtsd" in name:
        p.requires_grad_(False)
adapter_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "Direc_" in n)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"{args.task} seed={args.seed} | warmup={warmup_steps} | adapter={adapter_params:,} | trainable={trainable_params:,}")

glue_metric = load("glue", args.task, experiment_id=f"{args.task}-{args.seed}")  # tránh đụng cache khi chạy song song


def compute_metrics(p: EvalPrediction):
    pred = p.predictions.squeeze() if args.task == "stsb" else np.argmax(p.predictions, axis=-1)
    return glue_metric.compute(predictions=pred, references=p.label_ids)


trainer = Direc_Trainer(
    model,
    Direc_TrainingArguments(
        ortho_lambda=1,  # = 1: trọng số loss động (Công thức 7-10)
        output_dir=os.path.join(args.out_dir, "tmp"),
        num_train_epochs=EPOCHS, max_steps=args.max_steps,
        per_device_train_batch_size=task["batch"], per_device_eval_batch_size=128,
        learning_rate=task["lr"], weight_decay=0.01,  # AdamW + lịch tuyến tính: mặc định của Trainer
        eval_strategy="epoch", logging_steps=50, seed=args.seed, data_seed=args.seed,
        save_strategy="no", report_to="none",  # [SỬA] không lưu checkpoint, không dùng wandb
    ),
    train_dataset=train, eval_dataset=validation, compute_metrics=compute_metrics,
    data_collator=DataCollatorWithPadding(tokenizer),
)
start = time.time()
trainer.train()

for name, module in model.named_modules():
    if isinstance(module, Direc_Linear) and not module.Direc_Stsd["default"].any():
        raise RuntimeError(f"{name} chưa chọn TSD")

key = f"eval_{task['metric']}"
history = [dict(epoch=h["epoch"], score=h[key], eval_loss=h["eval_loss"]) for h in trainer.state.log_history if key in h]
# score: epoch cuối (điểm chính). score_min_loss: epoch có validation loss nhỏ nhất, như load_best_model_at_end của repo.
result = dict(
    task=args.task, metric=task["metric"], seed=args.seed, model=MODEL, r=args.r, lora_alpha=args.lora_alpha,
    s_tsd=8, warmup_steps=warmup_steps, total_steps=trainer.state.global_step, lr=task["lr"], batch_size=task["batch"],
    epochs=EPOCHS, tsd_select=args.tsd_select, adapter_params=adapter_params, trainable_params=trainable_params,
    score=history[-1]["score"], score_min_loss=min(history, key=lambda h: h["eval_loss"])["score"], per_epoch=history,
    minutes=round((time.time() - start) / 60, 1),
    peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
)
if args.max_steps < 0:
    folder = os.path.join(args.out_dir, args.task)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"seed{args.seed}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(result, f, indent=2)
    os.replace(path + ".tmp", path)  # chỉ có file .json khi lượt đã xong hẳn
print(json.dumps(result, indent=2))
