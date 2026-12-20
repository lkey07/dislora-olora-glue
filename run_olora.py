"""OLoRA trên GLUE với DeBERTaV3-base, cùng thiết lập với run_dislora.py để so sánh.

OLoRA (Büyükakyüz, 2024, arXiv 2406.01775) dùng bản cài sẵn trong PEFT: W0 = QR, khởi tạo B = Q[:, :r], A = R[:r],
trừ phần s*B*A khỏi W0 rồi đóng băng W0, học cả A và B.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset
from evaluate import load
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, EvalPrediction, Trainer,
    TrainerCallback, TrainingArguments, set_seed,
)

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "microsoft/deberta-v3-base"
# Batch, độ đo và số epoch giống hệt DisLoRA. LR được dò riêng nên truyền vào bằng --lr.
TASKS = {
    "rte": dict(batch=8, fields=("sentence1", "sentence2"), metric="accuracy"),
    "mrpc": dict(batch=8, fields=("sentence1", "sentence2"), metric="f1"),
    "stsb": dict(batch=8, fields=("sentence1", "sentence2"), metric="pearson"),
    "sst2": dict(batch=32, fields=("sentence",), metric="accuracy"),
    "qnli": dict(batch=32, fields=("question", "sentence"), metric="accuracy"),
}
EPOCHS, R, ALPHA, DROPOUT = 4, 16, 24, 0.1  # như DisLoRA
TARGETS = ["query_proj", "key_proj", "value_proj"]
PROBE_TRAIN_MAX = 10_000

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=TASKS, required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--lr", type=float, required=True)
parser.add_argument("--probe", action="store_true", help="Dò LR: học trên 90%% tập train, chấm trên 10%% còn lại")
parser.add_argument("--out_dir", default=os.path.join(HERE, "results", "olora"))
parser.add_argument("--max_steps", type=int, default=-1, help="Chỉ dùng để chạy thử")
args = parser.parse_args()
task = TASKS[args.task]
regression = args.task == "stsb"
device = "cuda" if torch.cuda.is_available() else "cpu"

set_seed(args.seed)
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1 if regression else 2).to(device)
ds = load_dataset("nyu-mll/glue", args.task)
if args.probe:
    # Cách chia cố định (seed 42) để mọi LR và mọi seed được chấm trên cùng một phần 10%. Không đụng tới validation.
    split = ds["train"].train_test_split(test_size=0.1, seed=42)
    raw_train, raw_eval = split["train"], split["test"]
    raw_train = raw_train.select(range(min(len(raw_train), PROBE_TRAIN_MAX)))
else:
    raw_train, raw_eval = ds["train"], ds["validation"]


def process_fn(example):
    out = tokenizer(*(example[f] for f in task["fields"]), truncation=True, max_length=128)
    return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"], "labels": example["label"]}


train = raw_train.map(process_fn, remove_columns=raw_train.column_names, batched=True)
evaluation = raw_eval.map(process_fn, remove_columns=raw_eval.column_names, batched=True)

model = get_peft_model(model, LoraConfig(
    r=R, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules=TARGETS, init_lora_weights="olora",
))
# pooler và classifier được khởi tạo ngẫu nhiên nên phải được học, như bên DisLoRA.
for head in (model.base_model.model.pooler, model.base_model.model.classifier):
    head.requires_grad_(True)
adapter_params = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
lora_b = [p for n, p in model.named_parameters() if "lora_B" in n]


@torch.no_grad()
def ortho_drift():
    """Độ lệch trực giao của B: trung bình ||B^T B - I||_F trên 36 lớp. Bằng 0 khi B trực chuẩn."""
    eye = torch.eye(R, device=device)
    return sum(torch.linalg.norm(b.T @ b - eye).item() for b in lora_b) / len(lora_b)


drift = [ortho_drift()]
print(f"{args.task} seed={args.seed} lr={args.lr:g} | adapter={adapter_params:,} | trainable={trainable_params:,} | "
      f"lệch trực giao lúc đầu={drift[0]:.1e}")
assert len(lora_b) == 36 and drift[0] < 1e-3, "B không trực chuẩn lúc khởi tạo: OLoRA chưa được áp dụng đúng"


class DriftCallback(TrainerCallback):
    def on_epoch_end(self, *_, **__):
        drift.append(ortho_drift())


glue_metric = load("glue", args.task, experiment_id=f"{args.task}-{args.lr:g}-{args.seed}-{args.probe}")  # tránh đụng cache khi chạy song song
collapsed = []


def compute_metrics(p: EvalPrediction):
    pred = np.nan_to_num(p.predictions.squeeze()) if regression else np.argmax(p.predictions, axis=-1)
    collapsed.append(bool(np.ptp(pred) < 1e-3))  # sập: dự đoán cùng một giá trị cho mọi mẫu
    return {k: float(np.nan_to_num(v)) for k, v in glue_metric.compute(predictions=pred, references=p.label_ids).items()}


trainer = Trainer(
    model,
    TrainingArguments(
        output_dir=os.path.join(args.out_dir, "tmp"),
        num_train_epochs=EPOCHS, max_steps=args.max_steps,
        per_device_train_batch_size=task["batch"], per_device_eval_batch_size=128,
        learning_rate=args.lr, weight_decay=0.01,  # AdamW, lịch tuyến tính không warmup (mặc định), như DisLoRA
        eval_strategy="epoch", logging_steps=50, seed=args.seed, data_seed=args.seed,
        save_strategy="no", report_to="none", label_names=["labels"], use_cpu=device == "cpu",
    ),
    train_dataset=train, eval_dataset=evaluation, compute_metrics=compute_metrics,
    data_collator=DataCollatorWithPadding(tokenizer), callbacks=[DriftCallback()],
)
start = time.time()
trainer.train()

key = f"eval_{task['metric']}"
history = [dict(epoch=h["epoch"], score=h[key], eval_loss=h["eval_loss"]) for h in trainer.state.log_history if key in h]
for h, c in zip(history, collapsed):
    h["collapsed"] = c
best = min(history, key=lambda h: h["eval_loss"] if np.isfinite(h["eval_loss"]) else float("inf"))
result = dict(
    method="olora", task=args.task, metric=task["metric"], seed=args.seed, lr=args.lr, probe=args.probe, model=MODEL,
    r=R, lora_alpha=ALPHA, batch_size=task["batch"], epochs=EPOCHS, total_steps=trainer.state.global_step,
    train_rows=len(train), eval_rows=len(evaluation), adapter_params=adapter_params, trainable_params=trainable_params,
    score=history[-1]["score"], score_min_loss=best["score"], best_epoch=best["epoch"], collapsed=best["collapsed"],
    ortho_drift=drift, per_epoch=history, minutes=round((time.time() - start) / 60, 1),
    peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
)
if args.max_steps < 0:
    folder = os.path.join(args.out_dir, args.task)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"lr{args.lr:g}_seed{args.seed}.json" if args.probe else f"seed{args.seed}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(result, f, indent=2)
    os.replace(path + ".tmp", path)  # chỉ có file .json khi lượt đã xong hẳn
print(json.dumps(result, indent=2))
