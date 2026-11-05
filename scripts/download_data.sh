#!/usr/bin/env bash
# Tải PhoNER_COVID19 (word-level + syllable-level) từ repo chính thức của VinAI
# https://github.com/VinAIResearch/PhoNER_COVID19
# Chạy từ thư mục gốc của repo:  bash scripts/download_data.sh
set -euo pipefail

BASE_URL="https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/main/data"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data"

for level in word syllable; do
  mkdir -p "${DATA_DIR}/${level}"
  for split in train dev test; do
    for ext in conll json; do
      file="${split}_${level}.${ext}"
      echo "-> ${level}/${file}"
      curl -fsSL "${BASE_URL}/${level}/${file}" -o "${DATA_DIR}/${level}/${file}"
    done
  done
done

echo "Hoàn tất. Dữ liệu nằm trong: ${DATA_DIR}"
