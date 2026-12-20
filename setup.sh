#!/usr/bin/env bash
# Cài thư viện và tải code DisLoRA chính thức, ghim đúng commit nhóm đã dùng.
# Dùng Python khác: PYTHON=/duong/dan/python bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
"$PYTHON" -m pip install -r requirements.txt
if [ ! -d DisLoRA/Direc_LoRA ]; then
  git init -q DisLoRA
  git -C DisLoRA fetch -q --depth 1 https://github.com/Pioneer-wxh/Directional-SVD-Low-Rank-Adaptation-DisLoRA.git 78339da5e21829a4608b2f3fbf2fcbdbfd042cc1
  git -C DisLoRA checkout -q FETCH_HEAD
fi
"$PYTHON" -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'KHÔNG THẤY, chỉ chạy thử được')"
