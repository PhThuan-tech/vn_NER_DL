#!/usr/bin/env bash
# Tải embedding PhoW2V (Word2Vec tiếng Việt của VinAI, 100 chiều) vào data/embeddings/.
# Nguồn và hướng dẫn: https://github.com/datquocnguyen/PhoW2V
# Chạy từ thư mục gốc của repo (cần Git Bash trên Windows):
#     bash scripts/download_phow2v.sh            # tải cả hai bản (mức từ + mức âm tiết)
#     bash scripts/download_phow2v.sh word       # chỉ mức từ     (dùng với --level word)
#     bash scripts/download_phow2v.sh syllable   # chỉ mức âm tiết (dùng với --level syllable)
# Tải xong KHÔNG cần giải nén: train.py đọc thẳng file .zip (--pretrained-emb <file>).
# Có thể chạy lại an toàn: file đã tải đủ thì bỏ qua, tải dở thì tiếp tục từ chỗ dừng.
set -euo pipefail

BASE_URL="https://public.vinai.io"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/data/embeddings"        # data/ đã được gitignore, không commit file này
WHICH="${1:-all}"

case "${WHICH}" in
  word)     LEVELS="words" ;;
  syllable) LEVELS="syllables" ;;
  all)      LEVELS="words syllables" ;;
  *) echo "Cách dùng: bash scripts/download_phow2v.sh [word|syllable|all]"; exit 1 ;;
esac

mkdir -p "${OUT_DIR}"

for level in ${LEVELS}; do
  name="word2vec_vi_${level}_100dims.zip"
  dest="${OUT_DIR}/${name}"

  if [ -f "${dest}" ] && python -c "import sys, zipfile; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)" "${dest}" 2>/dev/null; then
    echo "-> ${name}: đã có và là file zip hợp lệ, bỏ qua"
    continue
  fi

  echo "-> Tải ${name} (file lớn, có thể mất vài phút)"
  # Thanh tiến trình chỉ hiện khi chạy trong terminal thật (tránh rác khi ghi log)
  if [ -t 2 ]; then PROGRESS="--progress-bar"; else PROGRESS="-sS"; fi
  # -C - : tiếp tục tải dở; --retry: thử lại khi đứt mạng; --connect-timeout: báo lỗi sớm nếu không kết nối được
  if ! curl -fL -C - --retry 3 --connect-timeout 20 ${PROGRESS} "${BASE_URL}/${name}" -o "${dest}.part"; then
    echo ""
    echo "LỖI: không tải được ${BASE_URL}/${name}"
    echo "Nếu mạng chặn public.vinai.io, tải tay từ thư mục Google Drive trong README của PhoW2V:"
    echo "  https://drive.google.com/drive/folders/1NZhZFYbcwKzLpvvGdJUdPbwEVdVW4E3j"
    echo "rồi đặt file ${name} vào: ${OUT_DIR}"
    exit 1
  fi
  mv "${dest}.part" "${dest}"

  # Kiểm tra file tải về đúng là zip (tránh trường hợp server trả trang lỗi HTML)
  if ! python -c "import sys, zipfile; sys.exit(0 if zipfile.is_zipfile(sys.argv[1]) else 1)" "${dest}"; then
    echo "LỖI: ${name} không phải file zip hợp lệ (tải hỏng). Xoá file rồi chạy lại: rm \"${dest}\""
    exit 1
  fi
done

echo ""
echo "Hoàn tất. File nằm trong: ${OUT_DIR}"
ls -lh "${OUT_DIR}"
echo ""
echo "Dùng thử (mỗi mức token dùng đúng bản của nó):"
echo "  python -m src.bilstm_crf.train --level word --pretrained-emb data/embeddings/word2vec_vi_words_100dims.zip"
echo "  python -m src.bilstm_crf.train --level syllable --pretrained-emb data/embeddings/word2vec_vi_syllables_100dims.zip"
