# DisLoRA và OLoRA trên GLUE

Repo gồm hai thực nghiệm với DeBERTaV3-base, rank 16, 5 seed:

1. **Tái hiện DisLoRA** ([She et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.694/)) trên 5 trong 9 tập GLUE của bài báo: SST-2, MRPC, QNLI, RTE, STS-B.
2. **So sánh với OLoRA** ([Büyükakyüz, 2024](https://arxiv.org/abs/2406.01775)) trên cùng 5 tập và cùng thiết lập.

*English: a reproduction of DisLoRA on five GLUE tasks, plus a comparison with OLoRA under the same setup. Commands are below; code comments are in Vietnamese.*

## Kết quả

Trung bình ± độ lệch chuẩn qua 5 seed, chấm trên tập validation.

| Tập | Độ đo | DisLoRA (bài báo) | DisLoRA (chạy lại) | OLoRA (tự chạy) | DisLoRA − OLoRA | p |
|---|---|---|---|---|---|---|
| SST-2 | Accuracy | 95.65 ± 0.42 | 95.50 ± 0.39 | 95.60 ± 0.39 | −0.09 | 0.719 |
| MRPC | F1 | 93.12 ± 0.57 | 92.62 ± 0.70 | 91.56 ± 0.89 | +1.06 | 0.073 |
| QNLI | Accuracy | 94.60 ± 0.25 | 94.33 ± 0.14 | 94.10 ± 0.18 | +0.23 | 0.058 |
| RTE | Accuracy | 85.92 ± 1.53 | 84.98 ± 2.26 | 81.44 ± 4.25 | +3.54 | 0.151 |
| STS-B | Pearson | 89.73 ± 1.01 | 91.65 ± 0.27 | 91.38 ± 0.17 | +0.27 | 0.101 |

DisLoRA có điểm trung bình cao hơn ở 4/5 tập, nhưng chưa tập nào khác biệt có ý nghĩa thống kê (kiểm định Welch, p > 0.05). Điểm từng seed nằm trong [`ket_qua/tung_seed.csv`](ket_qua/tung_seed.csv).

## Chạy trên Colab

| Notebook | Nội dung |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lkey07/dislora-olora-glue/blob/main/notebooks/1_DisLoRA_GLUE.ipynb) | Tái hiện DisLoRA |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lkey07/dislora-olora-glue/blob/main/notebooks/2_OLoRA_GLUE.ipynb) | OLoRA và bảng so sánh |

Chọn GPU L4 rồi **Run all**. Kết quả được lưu vào Google Drive của bạn sau mỗi lượt. Nếu bị ngắt, chỉ cần Run all lại, lượt đã xong sẽ được bỏ qua.

## Chạy trên máy có GPU

Cần Linux, Python 3.12 và GPU NVIDIA.

```bash
git clone https://github.com/lkey07/dislora-olora-glue.git
cd dislora-olora-glue
python -m venv .venv && source .venv/bin/activate
bash setup.sh                         # cài thư viện, tải code DisLoRA của tác giả

python run_all.py dislora --thu       # chạy thử 30 bước mỗi tập
python run_all.py dislora --jobs 3    # tái hiện DisLoRA: 25 lượt
python run_all.py olora --jobs 3      # dò LR (60 lượt) rồi chạy OLoRA (25 lượt)
python compare.py                     # in bảng so sánh
```

- `--jobs` là số lượt chạy cùng lúc, mặc định là 1. Mức 3 đã dùng trên L4 24 GB; QNLI tự giới hạn ở 2 lượt vì mỗi lượt cần khoảng 7 GB.
- Muốn chạy nhanh hơn, bỏ qua bước dò LR: `python run_all.py olora --lr 3e-4 --jobs 3`.
- Chỉ chạy vài tập: thêm `--tasks rte mrpc`.
- Chạy đúng một lượt: `python run_dislora.py --task rte --seed 42` hoặc `python run_olora.py --task rte --seed 42 --lr 3e-4`.

Thời gian mỗi lượt đo trên L4, khi chạy 2–3 lượt cùng lúc:

| | RTE | MRPC | STS-B | SST-2 | QNLI |
|---|---|---|---|---|---|
| DisLoRA | ~7 phút | ~7 phút | ~11 phút | ~1 giờ | ~2,2 giờ |
| OLoRA | ~5 phút | ~5 phút | ~7 phút | ~0,9 giờ | ~2 giờ |

## Thiết lập

| | DisLoRA | OLoRA |
|---|---|---|
| Mô hình | DeBERTaV3-base, adapter ở query, key, value | như bên trái |
| Adapter | r = 16, α = 24, dropout 0.1 | như bên trái |
| Huấn luyện | 4 epoch, AdamW, weight decay 0.01, LR giảm tuyến tính, tối đa 128 token | như bên trái |
| Batch | 8 (RTE, MRPC, STS-B), 32 (SST-2, QNLI) | như bên trái |
| Seed | 42, 43, 44, 45, 46 | như bên trái |
| Điểm báo cáo | epoch có validation loss nhỏ nhất | như bên trái |
| Tham số adapter | 885,600 | 884,736 |
| Khởi tạo | SVD của W₀ | QR của W₀ |
| Trực giao | có loss ràng buộc khi huấn luyện | chỉ lúc khởi tạo |
| Learning rate | Bảng 4 của bài báo: 1e-3 (SST-2), 3e-3 (các tập còn lại) | 3e-4, tự dò |

### Cách chọn learning rate cho OLoRA

Bài OLoRA không có thực nghiệm trên GLUE, nên LR được dò trong {1e-4, 3e-4, 1e-3, 3e-3}. Mỗi mức chạy 3 seed, học trên 90% tập train (tối đa 10.000 câu) và chấm trên 10% còn lại. Điểm dò nằm trong [`ket_qua/olora_do_lr.csv`](ket_qua/olora_do_lr.csv).

Các LR kém mức cao nhất dưới 1 điểm được coi là ngang nhau, khi đó ưu tiên 3e-4, là LR của bài OLoRA.

> **Lưu ý:** quy tắc khi ngang nhau đã được đổi giữa chừng. Ban đầu nhóm lấy LR nhỏ nhất, tức 1e-4 cho RTE và STS-B. Sau khi có điểm validation ở 1e-4, nhóm chạy thêm 3e-4 và thấy OLoRA tốt hơn, nên đổi sang quy tắc hiện tại trước khi chạy SST-2 và QNLI. Với LR 1e-4, OLoRA đạt 80.29 ± 3.69 trên RTE (p = 0.048) và 90.95 ± 0.10 trên STS-B (p = 0.003), tức là DisLoRA hơn rõ hơn. Kết luận về hai tập này phụ thuộc vào LR của OLoRA.

## Khác gì so với code gốc của DisLoRA

`setup.sh` tải [code chính thức](https://github.com/Pioneer-wxh/Directional-SVD-Low-Rank-Adaptation-DisLoRA) ở commit `78339da`. File trong `Direc_LoRA/` được giữ nguyên. `run_dislora.py` viết lại từ `GLUEBenchmark.py`, các chỗ thay đổi được đánh dấu `[SỬA]`:

- **Chọn TSD:** lấy 8 hướng có độ thay đổi *lớn nhất* như Mục 3.2 của bài báo. Code gốc lấy các hướng nhỏ nhất; dùng `--tsd_select repo` để chạy theo cách đó.
- **Warmup:** tính theo số mẫu train, bằng 1/3 tổng số bước. Code gốc tính theo số split nên warmup bằng 0.
- **Bộ đếm bước:** nhân đôi cho query và key, vì DeBERTa gọi hai lớp này 2 lần mỗi bước.
- **Lớp phân loại:** pooler và classifier được huấn luyện, vì chúng khởi tạo ngẫu nhiên.
- **Khác:** đặt seed cho toàn bộ quá trình, đệm theo batch thay vì luôn đệm tới 128 token.

OLoRA dùng bản có sẵn trong PEFT 0.15.2 (`init_lora_weights="olora"`).

## Cấu trúc

```
run_dislora.py   huấn luyện DisLoRA, một tập và một seed
run_olora.py     huấn luyện OLoRA, một tập và một seed
run_all.py       chạy toàn bộ, tự bỏ qua lượt đã xong
compare.py       in bảng so sánh từ thư mục results/
notebooks/       hai notebook Colab
ket_qua/         kết quả đã chạy
```

## Trích dẫn và giấy phép

Phương pháp và code gốc thuộc về tác giả các bài báo:

- *DisLoRA: Task-specific Low-Rank Adaptation via Orthogonal Basis from Singular Value Decomposition*, EMNLP 2025.
- *OLoRA: Orthonormal Low-Rank Adaptation of Large Language Models*, arXiv 2406.01775.

Repo này dùng giấy phép Apache 2.0, giống code gốc của DisLoRA.
