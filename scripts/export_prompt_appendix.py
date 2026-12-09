"""Xuất phụ lục A của báo cáo (prompt LLM và 5 ví dụ mẫu) ra `paper/appendix_prompt.tex` để `\\input` vào `main.tex`.

Chạy từ THƯ MỤC GỐC repo (không cần mạng, không gọi LLM):

    python scripts/export_prompt_appendix.py

Lấy trực tiếp từ `src/llm/prompt.py` và `results/llm/llm-k5-word-seed42_meta.json`, nên phụ lục luôn khớp với prompt đã chạy
(kiểm tra mã băm phiên bản prompt ghi trong meta).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common.data import load_split                                    # noqa: E402
from src.llm.prompt import PROMPT_VERSION, build_system_prompt, build_user_prompt   # noqa: E402

META = ROOT / "results" / "llm" / "llm-k5-word-seed42_meta.json"
OUT = ROOT / "paper" / "appendix_prompt.tex"


_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text: str) -> str:
    """Thoát ký tự đặc biệt của LaTeX (một lượt, để không thoát lại phần đã thoát) và đổi dấu nháy thẳng thành nháy cong."""
    out, open_quote = [], True
    for ch in text:
        if ch == '"':
            out.append("“" if open_quote else "”")
            open_quote = not open_quote
        else:
            out.append(_SPECIAL.get(ch, ch))
    return "".join(out)


def tex_lines(text: str) -> str:
    """Giữ nguyên các lần xuống dòng (dòng trống cần hộp rỗng, nếu không LaTeX báo "There's no line here to end")."""
    return "\\\\\n".join(row or "\\mbox{}" for row in tex_escape(text).split("\n"))


def main() -> None:
    meta = json.loads(META.read_text(encoding="utf-8"))
    if meta["prompt_version"] != PROMPT_VERSION:
        raise SystemExit(f"Prompt hiện tại là {PROMPT_VERSION} nhưng lần chạy ghi {meta['prompt_version']}: phụ lục sẽ không khớp.")
    train = load_split("train", "word")
    examples = [train[i] for i in meta["fewshot_indices"]]
    system = build_system_prompt()
    user = build_user_prompt(["<câu cần gán nhãn>"], examples)    # lấy phần ví dụ mẫu đúng như đã gửi cho mô hình
    shown = user.split("Bây giờ hãy làm với câu sau.")[0].strip()

    parts = [
        "% Sinh tự động bởi scripts/export_prompt_appendix.py: KHÔNG sửa tay (chạy lại script để cập nhật).",
        f"Phiên bản prompt {PROMPT_VERSION} (mã băm \\texttt{{{meta['prompt_sha1']}}}); chỉ số câu train dùng làm ví dụ mẫu: "
        + ", ".join(map(str, meta["fewshot_indices"])) + ".",
        "",
        "\\paragraph{Chỉ dẫn hệ thống (dùng cho cả $k=0$ và $k=5$).}",
        "{\\footnotesize\\begin{quote}\\raggedright",
        tex_lines(system),
        "\\end{quote}}",
        "",
        "\\paragraph{Năm ví dụ mẫu (chỉ dùng khi $k=5$, đặt trước câu cần gán nhãn).}",
        "{\\footnotesize\\begin{quote}\\raggedright",
        tex_lines(shown),
        "\\end{quote}}",
    ]
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"Đã lưu {OUT.relative_to(ROOT)} ({len(system)} ký tự chỉ dẫn)")


if __name__ == "__main__":
    main()
