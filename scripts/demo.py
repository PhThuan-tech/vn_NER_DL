"""Demo cục bộ: so sánh BiLSTM-CRF, PhoBERT, XLM-R và Gemini trên PhoNER_COVID19.

Chạy từ THƯ MỤC GỐC repo:

    python scripts/demo.py                 # mở http://127.0.0.1:7860
    python scripts/demo.py --no-live       # chỉ chế độ ví dụ từ tập test (không nạp mô hình)

Ba tab:
  1. Ví dụ từ tập test: nhãn gốc và dự đoán ĐÃ LƯU của từng mô hình (không chạy lại mô hình, không gọi API).
  2. Nhập câu mới: chạy các checkpoint có trên máy (BiLSTM-CRF, PhoBERT; XLM-R nếu có checkpoint).
  3. Kết quả thực nghiệm: bảng F1 tính lại từ các file dự đoán, ghi rõ phạm vi (toàn bộ test hay 500 câu).
Chỉ mở trên localhost; không cần Internet, không cần khoá API.
"""
import argparse
import html
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")    # không gửi thống kê sử dụng ra ngoài
import gradio as gr                                                          # noqa: E402

from src.common.data import bio_spans                                        # noqa: E402
from src.demo import live                                                    # noqa: E402
from src.demo.cached import CACHED_MODELS, EXAMPLES, CachedData, results_markdown   # noqa: E402
from src.demo.render import classify, entity_table, legend, render           # noqa: E402
from src.demo.text import token_char_spans, tokenize_syllables, tokenize_words, tokens_to_text   # noqa: E402

DEBUG = False
MAX_CHARS = 1000
COLOR_MODES = {"Theo đúng/sai so với nhãn gốc": "status", "Theo loại thực thể": "type"}


def _card(title: str, note: str, body: str, extra: str = "") -> str:
    note_html = f'<span style="color:#666;font-size:12px;margin-left:8px">{html.escape(note)}</span>' if note else ""
    return (f'<div style="margin:10px 0 14px 0"><div style="font-weight:600;margin-bottom:4px">{html.escape(title)}'
            f"{note_html}</div>{body}{extra}</div>")


def _details(inner: str, label: str = "Danh sách thực thể") -> str:
    return (f'<details style="margin-top:4px"><summary style="cursor:pointer;font-size:13px;color:#444">{label}'
            f"</summary>{inner}</details>")


def _message(text: str) -> str:
    return (f'<div style="background:#f6f5f1;color:#444;border-radius:8px;padding:10px 12px;font-size:14px">'
            f"{html.escape(text)}</div>")


def _error(exc: Exception) -> str:
    msg = f"Có lỗi: {type(exc).__name__}: {exc}"
    if DEBUG:
        msg += "\n" + traceback.format_exc()
    return _message(msg)


# ------------------------------------------------------------------ tab 1: ví dụ từ tập test
def build_example_view(data: CachedData):
    def show(idx, mode_label):
        try:
            if idx is None:
                return _message("Chọn một ví dụ hoặc nhập chỉ số câu (0–2999).")
            idx = int(idx)
            if not 0 <= idx < data.n_sentences():
                return _message(f"Chỉ số câu phải trong khoảng 0–{data.n_sentences() - 1}.")
            color_by = COLOR_MODES[mode_label]
            g_tokens, g_tags = data.gold[idx]
            text, spans = tokens_to_text(g_tokens)
            g_ents = bio_spans(g_tags)
            in_subset = idx in data.subset
            parts = [
                f'<div style="font-size:13px;color:#555;margin-bottom:6px">Câu test #{idx} · {len(g_ents)} thực thể gốc · '
                f'{"thuộc" if in_subset else "không thuộc"} 500 câu test cố định'
                f'{"" if in_subset else " (nên không có dự đoán của Gemini)"}</div>',
                legend(color_by),
                _card("Nhãn gốc (gold)", "", render(text, spans, [(e, None) for e in g_ents], color_by="type"),
                      _details(entity_table(text, spans, [(e, None) for e in g_ents]))),
            ]
            for m in CACHED_MODELS:
                row, why = data.prediction(m.run, idx)
                if row is None:
                    parts.append(_card(m.name, m.note, _message(why)))
                    continue
                r_text, r_spans = tokens_to_text(row["tokens"])
                ents, missed = classify(row["gold"], row["pred"])
                counts = {}
                for _, st in ents:
                    counts[st] = counts.get(st, 0) + 1
                if missed:
                    counts["bỏ sót"] = len(missed)
                summary = " · ".join(f"{k} {v}" for k, v in counts.items()) or "không dự đoán thực thể nào"
                shown = ents if color_by == "status" else [(e, None) for e, _ in ents]
                body = render(r_text, r_spans, shown, missed if color_by == "status" else None, color_by=color_by)
                parts.append(_card(m.name, f"{m.note} · {summary}", body,
                                   _details(entity_table(r_text, r_spans, ents, missed))))
            return "".join(parts)
        except Exception as exc:                              # noqa: BLE001
            return _error(exc)

    choices = [(f"#{i} · {desc}", i) for i, desc in EXAMPLES]
    with gr.Row():
        pick = gr.Dropdown(choices=choices, value=EXAMPLES[0][0], label="Ví dụ chọn sẵn", scale=3)
        idx_box = gr.Number(value=EXAMPLES[0][0], label="Hoặc nhập chỉ số câu test (0–2999)", precision=0, scale=1)
    with gr.Row():
        mode = gr.Radio(list(COLOR_MODES), value=list(COLOR_MODES)[0], label="Tô màu", scale=3)
        go = gr.Button("Xem câu này", variant="primary", scale=1)
    out = gr.HTML()
    gr.Markdown("Ghi chú: *thừa* = dự đoán không chồng lên thực thể gốc nào (FP); *bỏ sót* = thực thể gốc không có "
                "dự đoán nào chồng lên (FN, viền cam đứt). *Sai ranh giới* và *nhầm loại* đều là sai ở mức thực thể. "
                "Mỗi mô hình được xét ở mức token của chính nó, như trong báo cáo.")
    pick.change(lambda i: i, inputs=pick, outputs=idx_box).then(show, inputs=[idx_box, mode], outputs=out)
    go.click(show, inputs=[idx_box, mode], outputs=out)
    idx_box.submit(show, inputs=[idx_box, mode], outputs=out)
    mode.change(show, inputs=[idx_box, mode], outputs=out)
    return show, idx_box, mode, out


# ------------------------------------------------------------------ tab 2: nhập câu mới
def build_live_view(device, enabled: bool):
    def status_md():
        if not enabled:
            return "Chế độ chạy mô hình đang tắt (`--no-live`)."
        return "\n".join(f"- **{m.name}**: {m.status}" for m in live.LIVE_MODELS)

    def run(text, chosen):
        try:
            text = (text or "").strip()
            if not text:
                return _message("Nhập một câu tiếng Việt rồi bấm Chạy.")
            if len(text) > MAX_CHARS:
                return _message(f"Câu dài {len(text)} ký tự; giới hạn {MAX_CHARS} ký tự cho demo.")
            if not enabled:
                return _message("Chế độ chạy mô hình đang tắt (khởi động lại không có --no-live).")
            syl = tokenize_syllables(text)
            if not syl:
                return _message("Không tìm thấy từ nào trong câu.")
            words, how = tokenize_words(text)
            parts = [f'<div style="font-size:13px;color:#555;margin-bottom:6px">{len(syl)} âm tiết · {len(words)} từ '
                     f'(tách từ: {html.escape(how)}). Câu mới không có nhãn gốc nên chỉ hiển thị dự đoán, '
                     f"không chấm đúng/sai.</div>", legend("type")]
            for m in live.LIVE_MODELS:
                if m.name not in (chosen or []):
                    continue
                if not m.ok:
                    parts.append(_card(m.name, "", _message(f"Không chạy được: {m.status}")))
                    continue
                tokens = words if m.level == "word" else syl
                try:
                    tags, secs = live.predict(m, tokens, device)
                except Exception as exc:                  # noqa: BLE001
                    parts.append(_card(m.name, "", _error(exc)))
                    continue
                spans = token_char_spans(text, tokens)
                shown_text = text
                if spans is None:
                    shown_text, spans = tokens_to_text(tokens)
                ents = [(e, None) for e in bio_spans(tags)]
                note = f"mức {'từ' if m.level == 'word' else 'âm tiết'} · {secs * 1000:.0f} ms ({device.type})"
                parts.append(_card(m.name, note, render(shown_text, spans, ents, color_by="type"),
                                   _details(entity_table(shown_text, spans, ents))))
            if len(parts) == 2:
                parts.append(_message("Chưa chọn mô hình nào."))
            parts.append(_message("Gemini không chạy trực tiếp trong demo: dự đoán của Gemini chỉ có cho 500 câu test "
                                  "(xem tab Ví dụ từ tập test)."))
            return "".join(parts)
        except Exception as exc:                          # noqa: BLE001
            return _error(exc)

    gr.Markdown(status_md())
    available = [m.name for m in live.LIVE_MODELS if m.ok] if enabled else []
    text = gr.Textbox(label="Câu tiếng Việt", lines=3,
                      placeholder="Ví dụ: Bệnh nhân 91 là phi công người Anh, đang điều trị tại Bệnh viện Chợ Rẫy.")
    chosen = gr.CheckboxGroup([m.name for m in live.LIVE_MODELS], value=available, label="Mô hình")
    with gr.Row():
        go = gr.Button("Chạy", variant="primary")
        clear = gr.Button("Xoá")
    gr.Examples(examples=[
        "Bệnh nhân 91 là phi công người Anh, đang điều trị tại Bệnh viện Chợ Rẫy.",
        "Ngày 12/3, Bộ Y tế công bố thêm 5 ca mắc COVID-19 tại Hà Nội và TP. HCM.",
        "Trời hôm nay đẹp quá.",
    ], inputs=text, label="Câu thử")
    out = gr.HTML()
    gr.Markdown("Giới hạn: mô hình mức từ cần câu đã tách từ; demo dùng pyvi để tách, trong khi bộ dữ liệu được tách "
                "bằng công cụ khác, nên kết quả trên câu mới có thể khác đôi chút so với trên tập test. Có thể tự gõ "
                "dấu `_` để chỉ định từ ghép (ví dụ `Bệnh_viện Chợ_Rẫy`).")
    go.click(run, inputs=[text, chosen], outputs=out)
    text.submit(run, inputs=[text, chosen], outputs=out)
    clear.click(lambda: ("", ""), outputs=[text, out])


# ------------------------------------------------------------------ ứng dụng
def main() -> None:
    global DEBUG
    p = argparse.ArgumentParser(description="Demo NER tiếng Việt (PhoNER_COVID19)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-live", action="store_true", help="không nạp mô hình (chỉ dùng dự đoán đã lưu)")
    p.add_argument("--device", default="auto", help="auto, cpu hoặc cuda")
    p.add_argument("--debug", action="store_true", help="hiện chi tiết lỗi trong giao diện")
    args = p.parse_args()
    DEBUG = args.debug

    print("Đang đọc dữ liệu test và dự đoán đã lưu...")
    data = CachedData()
    for run, why in data.missing.items():
        print(f"  [thiếu] {run}: {why}")
    try:
        results = results_markdown()
    except Exception as exc:                                  # noqa: BLE001
        results = f"Không tính được bảng kết quả: {exc}"

    import torch
    device = live.pick_device() if args.device == "auto" else torch.device(args.device)
    if not args.no_live:
        print(f"Đang nạp mô hình ({device.type})...")
        for m in live.LIVE_MODELS:
            live.load(m, device)
            print(f"  {m.name}: {m.status}")

    with gr.Blocks(title="Vietnamese NER – PhoNER_COVID19") as app:
        gr.Markdown("# Vietnamese Named Entity Recognition – PhoNER_COVID19\n"
                    "So sánh BiLSTM-CRF, PhoBERT, XLM-R và Gemini trên tin tức COVID-19 (10 loại thực thể).")
        with gr.Tabs():
            with gr.Tab("Ví dụ từ tập test"):
                show, idx_box, mode, out = build_example_view(data)
            with gr.Tab("Nhập câu mới"):
                build_live_view(device, not args.no_live)
            with gr.Tab("Kết quả thực nghiệm"):
                gr.Markdown(results)
        app.load(show, inputs=[idx_box, mode], outputs=out)

    app.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=False, show_error=DEBUG)


if __name__ == "__main__":
    main()
