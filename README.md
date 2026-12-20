# Tái hiện DisLoRA (EMNLP 2025) và so sánh với OLoRA trên GLUE

Đồ án môn CS221 – Xử lý Ngôn ngữ tự nhiên, Trường Đại học Công nghệ Thông tin, ĐHQG-HCM.
Giảng viên hướng dẫn: TS. Nguyễn Thị Quí.

**Nhóm 3**

| MSSV | Họ và tên |
|---|---|
| 24521030 | Phạm Quang Luân |
| 24520571 | Trần Nhật Hoàng |
| 24521026 | Hồ Hoàng Luân |
| 24520997 | Hồ Đình Long |

| Tài nguyên | Liên kết |
|---|---|
| Repository của nhóm | https://github.com/lkey07/dislora-olora-glue |
| Bài báo chính: DisLoRA | [She et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.694/) · [code gốc](https://github.com/Pioneer-wxh/Directional-SVD-Low-Rank-Adaptation-DisLoRA) (commit `78339da`) |
| Phương pháp so sánh: OLoRA | [Büyükakyüz, 2024](https://arxiv.org/abs/2406.01775) · bản có sẵn trong thư viện PEFT |

## Mục lục

1. [Giới thiệu](#1-giới-thiệu)
2. [Cấu trúc thư mục](#2-cấu-trúc-thư-mục)
3. [Kết quả tái hiện DisLoRA](#3-kết-quả-tái-hiện-dislora)
4. [Mở rộng: so sánh với OLoRA](#4-mở-rộng-so-sánh-với-olora)
5. [Kiểm chứng nhanh kết quả](#5-kiểm-chứng-nhanh-kết-quả)
6. [Dữ liệu](#6-dữ-liệu)
7. [Cài đặt và chạy lại](#7-cài-đặt-và-chạy-lại)
8. [Hạn chế](#8-hạn-chế)
9. [Tài liệu tham khảo và giấy phép](#9-tài-liệu-tham-khảo-và-giấy-phép)

## 1. Giới thiệu

LoRA fine-tune mô hình bằng cách giữ cố định trọng số gốc W₀ và chỉ học một phần cập nhật hạng thấp. Bài báo DisLoRA chỉ ra hai hạn chế của LoRA: không xác định hướng nào quan trọng với tác vụ (*task-specific directions*, TSD), và các hướng cập nhật có thể chồng lấn nhau.

DisLoRA xử lý hai hạn chế này như sau:

1. **Tách W₀ bằng SVD:** phần ứng với các giá trị suy biến lớn được cố định, phần ứng với r giá trị nhỏ nhất (W_res) được học.
2. **Tìm TSD:** học W_res trong 1/3 số bước đầu (warmup), rồi chọn 8 hướng thay đổi nhiều nhất so với độ mạnh ban đầu.
3. **Tăng cường TSD:** cố định 8 hướng đó, học thêm một hệ số cho mỗi hướng.
4. **Giữ các hướng trực giao:** thêm loss trực giao, với trọng số tự cân bằng theo loss tác vụ.

Đồ án gồm hai phần:

- **Tái hiện:** chạy lại DisLoRA với DeBERTaV3-base, rank 16, trên 5 trong 9 tập GLUE của bài báo: SST-2, MRPC, QNLI, RTE, STS-B.
- **Mở rộng:** so sánh với OLoRA trên cùng 5 tập. OLoRA cũng khởi tạo adapter trực giao (bằng phân rã QR), nhưng không giữ trực giao khi huấn luyện và không tìm TSD. Câu hỏi đặt ra: *khởi tạo trực giao đã đủ chưa, hay cần thêm hai phần đó?*

## 2. Cấu trúc thư mục

```
dislora-olora-glue/
├── run_dislora.py      huấn luyện DisLoRA, một tập và một seed
├── run_olora.py        huấn luyện OLoRA, một tập và một seed
├── run_all.py          chạy toàn bộ thực nghiệm, tự bỏ qua lượt đã xong
├── compare.py          in bảng so sánh
├── setup.sh            cài thư viện, tải code gốc của DisLoRA
├── requirements.txt    phiên bản thư viện đã dùng
├── notebooks/
│   ├── 1_DisLoRA_GLUE.ipynb    tái hiện DisLoRA trên Colab
│   └── 2_OLoRA_GLUE.ipynb      dò LR, chạy OLoRA và so sánh trên Colab
└── ket_qua/
    ├── tung_seed.csv           điểm từng seed của cả hai phương pháp
    └── olora_do_lr.csv         điểm khi dò learning rate cho OLoRA
```

## 3. Kết quả tái hiện DisLoRA

Trung bình ± độ lệch chuẩn qua 5 seed (42–46), chấm trên tập validation. Số của bài báo lấy từ Bảng 1, r = 16.

| Tập | Độ đo | LoRA (bài báo) | DisLoRA (bài báo) | DisLoRA (nhóm) | Nhóm − bài báo |
|---|---|---|---|---|---|
| SST-2 | Accuracy | 85.37 ± 0.34 | 95.65 ± 0.42 | 95.50 ± 0.39 | −0.15 |
| MRPC | F1 | 92.90 ± 0.53 | 93.12 ± 0.57 | 92.62 ± 0.70 | −0.50 |
| QNLI | Accuracy | 94.15 ± 4.32 | 94.60 ± 0.25 | 94.33 ± 0.14 | −0.27 |
| RTE | Accuracy | 84.47 ± 1.12 | 85.92 ± 1.53 | 84.98 ± 2.26 | −0.94 |
| STS-B | Pearson | 91.61 ± 0.35 | 89.73 ± 1.01 | 91.65 ± 0.27 | +1.92 |

**Nhận xét**

- Bốn tập lệch không quá 1 điểm so với bài báo. STS-B cao hơn 1.92 điểm, nhóm chưa xác định được nguyên nhân.
- RTE có ít dữ liệu nhất (2.490 câu train) và cũng dao động mạnh nhất giữa các seed.
- So với LoRA, 4/5 tập gần như ngang nhau. Riêng SST-2 cao hơn khoảng 10 điểm, nhưng số LoRA ở đây thấp bất thường: cũng trong Bảng 1, LoRA r = 32 đạt 95.13. Vì vậy nhóm không xem đây là lợi thế của DisLoRA. Nhóm không tự chạy lại LoRA.

### 3.1. Thiết lập

| Thành phần | Giá trị |
|---|---|
| Mô hình | `microsoft/deberta-v3-base`, adapter ở các lớp query, key, value |
| Adapter | r = 16, α = 24, dropout 0.1, 8 hướng TSD, 885.600 tham số (khoảng 0.48% mô hình) |
| Huấn luyện | 4 epoch, AdamW, weight decay 0.01, LR giảm tuyến tính, tối đa 128 token, fp32 |
| LR và batch | theo Bảng 4 của bài báo, xem [mục 6](#6-dữ-liệu) |
| Điểm báo cáo | epoch có validation loss nhỏ nhất, như code của tác giả |

### 3.2. Khác gì so với code gốc

Phần phương pháp (`Direc_LoRA/`) giữ nguyên của tác giả. `run_dislora.py` viết lại từ `GLUEBenchmark.py`, các chỗ thay đổi được đánh dấu `[SỬA]` trong code:

| | Code gốc | Nhóm |
|---|---|---|
| Chọn TSD | 8 hướng thay đổi **ít** nhất | 8 hướng thay đổi **nhiều** nhất, đúng như Mục 3.2 của bài báo |
| Độ dài warmup | tính theo số phần của bộ dữ liệu nên bằng 0 | 1/3 tổng số bước, đúng như bài báo |
| Bộ đếm bước của query, key | tăng 2 lần mỗi bước, vì DeBERTa gọi hai lớp này 2 lần | nhân đôi ngưỡng để mọi lớp hết warmup cùng lúc |
| Pooler và classifier | không có bước bật huấn luyện sau khi gắn adapter | được huấn luyện, vì hai lớp này khởi tạo ngẫu nhiên |
| Seed | cố định `manual_seed(42)` | đặt riêng cho từng lượt |

Muốn chọn TSD theo cách của code gốc, thêm `--tsd_select repo` khi chạy `run_dislora.py`.

## 4. Mở rộng: so sánh với OLoRA

| | OLoRA | DisLoRA |
|---|---|---|
| Khởi tạo | QR của W₀ | SVD của W₀ |
| Trực giao | chỉ lúc khởi tạo | có loss ràng buộc suốt quá trình huấn luyện |
| Tìm TSD | không | có |
| Tham số adapter | 884.736 | 885.600 |
| Learning rate | 3e-4, nhóm tự dò | theo bài báo DisLoRA |

Các thiết lập còn lại giống hệt [mục 3.1](#31-thiết-lập). Kết quả:

| Tập | Độ đo | OLoRA (nhóm) | DisLoRA (nhóm) | DisLoRA − OLoRA | p |
|---|---|---|---|---|---|
| SST-2 | Accuracy | 95.60 ± 0.39 | 95.50 ± 0.39 | −0.09 | 0.72 |
| MRPC | F1 | 91.56 ± 0.89 | 92.62 ± 0.70 | +1.06 | 0.07 |
| QNLI | Accuracy | 94.10 ± 0.18 | 94.33 ± 0.14 | +0.23 | 0.06 |
| RTE | Accuracy | 81.44 ± 4.25 | 84.98 ± 2.26 | +3.54 | 0.15 |
| STS-B | Pearson | 91.38 ± 0.17 | 91.65 ± 0.27 | +0.27 | 0.10 |

Cột p là kiểm định Welch trên 5 seed mỗi bên. Cột chênh lệch tính từ số chưa làm tròn.

**Nhận xét**

- SST-2, QNLI và STS-B gần như ngang nhau, chênh dưới 0.3 điểm.
- DisLoRA cao hơn và dao động ít hơn ở RTE và MRPC, hai tập ít dữ liệu nhất.
- Không tập nào khác biệt có ý nghĩa thống kê (p > 0.05). Trên GLUE, khởi tạo trực giao đã gần đủ; giữ trực giao và tìm TSD có thể giúp thêm khi ít dữ liệu, nhưng nhóm chưa khẳng định được.

### 4.1. Cách chọn learning rate cho OLoRA

Bài OLoRA không có thực nghiệm trên GLUE nên nhóm phải tự dò. Mỗi mức LR chạy 3 seed, học trên 90% tập train (tối đa 10.000 câu) và chấm trên 10% còn lại, không đụng tới validation.

| Tập | 1e-4 | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|---|
| SST-2 | 93.25 | **94.23** | 93.81 | 54.80 |
| MRPC | 86.83 | **89.34** | 80.70 | 78.07 |
| QNLI | 88.69 | **89.46** | 88.83 | 50.04 |
| RTE | 80.59 | **81.26** | 54.22 | 51.27 |
| STS-B | 91.38 | **91.28** | 91.23 | 0.49 |

Các mức kém mức cao nhất dưới 1 điểm được coi là ngang nhau, khi đó ưu tiên 3e-4, là LR của bài OLoRA. Theo quy tắc này, cả 5 tập đều chọn 3e-4 (in đậm).

> **Quy tắc này đã được đổi giữa chừng.** Ban đầu, khi ngang nhau nhóm lấy LR nhỏ nhất, tức 1e-4 cho RTE và STS-B. Sau khi có điểm validation ở 1e-4, nhóm chạy thêm 3e-4 và thấy OLoRA tốt hơn, nên đổi sang quy tắc hiện tại trước khi chạy SST-2 và QNLI. Với LR 1e-4, OLoRA đạt 80.29 ± 3.69 trên RTE (p = 0.048) và 90.95 ± 0.10 trên STS-B (p = 0.003), tức là DisLoRA hơn rõ hơn. Kết luận về hai tập này phụ thuộc vào LR của OLoRA.

## 5. Kiểm chứng nhanh kết quả

Không cần GPU, chỉ cần Python 3.10 trở lên. Lệnh sau đọc điểm từng seed trong `ket_qua/tung_seed.csv` và in lại trung bình, độ lệch chuẩn, chênh lệch và p của mục 3 và 4:

```bash
git clone https://github.com/lkey07/dislora-olora-glue.git
cd dislora-olora-glue
pip install scipy
python compare.py --nhom
```

## 6. Dữ liệu

Script tự tải dữ liệu [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) và mô hình từ Hugging Face, không cần tải tay.

| Tập | Tác vụ | Train | Validation | Batch | LR của DisLoRA |
|---|---|---|---|---|---|
| SST-2 | Phân loại cảm xúc | 67.349 | 872 | 32 | 1e-3 |
| MRPC | Nhận diện câu đồng nghĩa | 3.668 | 408 | 8 | 3e-3 |
| QNLI | Suy diễn hỏi – đáp | 104.743 | 5.463 | 32 | 3e-3 |
| RTE | Suy diễn văn bản | 2.490 | 277 | 8 | 3e-3 |
| STS-B | Độ tương đồng ngữ nghĩa | 5.749 | 1.500 | 8 | 3e-3 |

Đầu vào là một câu (SST-2) hoặc một cặp câu (các tập còn lại). Đầu ra là nhãn 2 lớp, riêng STS-B là điểm từ 0 đến 5.

## 7. Cài đặt và chạy lại

Nhóm chạy trên Google Colab với GPU NVIDIA L4 (24 GB), Python 3.12, PyTorch 2.6.0, Transformers 4.53.1, PEFT 0.15.2.

### 7.1. Trên Google Colab (khuyên dùng)

| Notebook | Nội dung |
|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lkey07/dislora-olora-glue/blob/main/notebooks/1_DisLoRA_GLUE.ipynb) | Tái hiện DisLoRA: 25 lượt |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lkey07/dislora-olora-glue/blob/main/notebooks/2_OLoRA_GLUE.ipynb) | OLoRA: dò LR 60 lượt, chạy chính thức 25 lượt, in bảng so sánh |

1. Chọn `Runtime → Change runtime type → L4 GPU`.
2. Chọn `Runtime → Run all` và cho phép truy cập Google Drive.
3. Notebook chạy thử 30 bước mỗi tập trước. Nếu cả 5 tập đều báo `OK` thì tự chạy thật.

Kết quả từng lượt được lưu vào `MyDrive/dislora_olora_glue`. Nếu bị ngắt, chỉ cần Run all lại, lượt đã xong sẽ được bỏ qua.

### 7.2. Trên máy Linux có GPU NVIDIA

```bash
git clone https://github.com/lkey07/dislora-olora-glue.git
cd dislora-olora-glue
python3.12 -m venv .venv && source .venv/bin/activate
bash setup.sh

python run_all.py dislora --thu       # chạy thử 30 bước mỗi tập
python run_all.py dislora --jobs 3    # tái hiện DisLoRA
python run_all.py olora --jobs 3      # dò LR rồi chạy OLoRA
python compare.py                     # so sánh các lượt vừa chạy
```

| Tham số của `run_all.py` | Ý nghĩa |
|---|---|
| `--jobs 3` | số lượt chạy cùng lúc, mặc định 1. QNLI tự giới hạn ở 2 lượt vì mỗi lượt cần khoảng 7 GB |
| `--lr 3e-4` | chỉ cho OLoRA: bỏ qua bước dò LR, dùng luôn mức nhóm đã chọn |
| `--tasks rte mrpc` | chỉ chạy vài tập |
| `--out <thư mục>` | nơi lưu kết quả, mặc định `results/` |

Chạy riêng một lượt:

```bash
python run_dislora.py --task rte --seed 42
python run_olora.py --task rte --seed 42 --lr 3e-4
```

### 7.3. Kết quả đầu ra

Mỗi lượt ghi một file, ví dụ `results/dislora/rte/seed42.json`. Các trường chính:

| Trường | Ý nghĩa |
|---|---|
| `score_min_loss` | điểm ở epoch có validation loss nhỏ nhất, là điểm dùng trong các bảng trên |
| `score` | điểm ở epoch cuối |
| `per_epoch` | điểm và validation loss của từng epoch |
| `minutes`, `peak_gpu_gb` | thời gian chạy và bộ nhớ GPU |

### 7.4. Thời gian chạy

Đo trên L4 khi chạy 2–3 lượt cùng lúc, tính cho mỗi lượt:

| | RTE | MRPC | STS-B | SST-2 | QNLI |
|---|---|---|---|---|---|
| DisLoRA | ~7 phút | ~7 phút | ~11 phút | ~1 giờ | ~2,2 giờ |
| OLoRA | ~5 phút | ~5 phút | ~7 phút | ~0,9 giờ | ~2 giờ |

## 8. Hạn chế

- Nhóm chỉ chạy 5 tập GLUE với rank 16, không chạy phần suy luận thường thức và toán trên Qwen2.5-7B của bài báo.
- Mỗi cấu hình có 5 seed nên khó phát hiện các chênh lệch nhỏ, nhất là trên RTE.
- LR của DisLoRA lấy theo bài báo, còn LR của OLoRA do nhóm dò trên một phần tập train, nên hai phương pháp không được chỉnh LR theo cùng một cách.
- Epoch báo cáo được chọn trên chính tập validation dùng để chấm, như code của tác giả, nên điểm có thể hơi lạc quan. Điều này áp dụng cho cả hai phương pháp.

## 9. Tài liệu tham khảo và giấy phép

- She et al. (2025). [DisLoRA: Task-specific Low-Rank Adaptation via Orthogonal Basis from Singular Value Decomposition](https://aclanthology.org/2025.emnlp-main.694/). EMNLP 2025.
- Büyükakyüz (2024). [OLoRA: Orthonormal Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2406.01775). arXiv:2406.01775.
- Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR 2022.
- He et al. (2023). [DeBERTaV3](https://arxiv.org/abs/2111.09543). arXiv:2111.09543.
- Wang et al. (2019). [GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding](https://arxiv.org/abs/1804.07461). ICLR 2019.

```bibtex
@inproceedings{yifei-etal-2025-dislora,
    title = "{D}is{L}o{RA}: Task-specific Low-Rank Adaptation via Orthogonal Basis from Singular Value Decomposition",
    author = "Yifei, She and Wei, Xinhao and Wang, Yulong",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.694/",
    doi = "10.18653/v1/2025.emnlp-main.694",
    pages = "13740--13755"
}
```

Repo dùng giấy phép Apache 2.0, giống code gốc của DisLoRA. Phương pháp và code gốc thuộc về tác giả các bài báo.
