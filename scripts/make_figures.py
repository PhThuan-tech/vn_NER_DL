"""Vẽ biểu đồ cho báo cáo (đầu ra 7): đường học, F1 theo loại, cơ cấu lỗi, ablation BiLSTM-CRF.

Chạy từ THƯ MỤC GỐC repo, hai bước:

    python scripts/make_figures.py fetch     # tải lịch sử huấn luyện từ W&B (cần .env), lưu results/figures_data/wandb_runs.json
    python scripts/make_figures.py plot      # vẽ mọi hình từ dữ liệu đã tải + file dự đoán; không cần mạng

Kết quả: `reports/figures/*.png` và `.svg`, kèm bảng số `reports/tables/*.md` (cùng số liệu để tra cứu, không chỉ nhìn hình).
Tách hai bước để vẽ lại nhanh và không phụ thuộc W&B sau khi đã tải.

Quy ước thiết kế (theo hướng dẫn trực quan hoá của nhóm):
- Màu theo THỰC THỂ, không theo thứ hạng: BiLSTM-CRF luôn xanh dương, Gemini k=5 luôn cam, Gemini k=0 luôn xanh ngọc;
  ba màu này đã qua bộ kiểm tra màu (kể cả người mù màu) khi so cặp bất kỳ. Xanh ngọc có độ tương phản thấp với nền,
  nên mọi hình có chú giải và marker khác HÌNH DẠNG (tròn, thoi, vuông), không dựa vào màu đơn thuần.
- Đường học: val là điểm nhấn (xanh dương), train là xám phụ; một trục, không dùng hai trục.
- Chữ dùng màu mực (không dùng màu của chuỗi dữ liệu); lưới mảnh, nhạt, nét liền.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))      # để import src.* khi chạy bằng đường dẫn file (xem CONTRIBUTING.md)

import numpy as np                  # noqa: E402

DATA_FILE = ROOT / "results" / "figures_data" / "wandb_runs.json"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"
PAPER_FIG_DIR = ROOT / "paper" / "figures"       # báo cáo ACL (LaTeX) lấy hình ở đây; thư mục này hiện bị .gitignore
PAPER_FIGURES = {"f1_per_type_test500", "error_structure_test500",            # thân bài
                 "val_curves_all_models", "recall_by_entity_length"}           # phụ lục C

# ---- Bảng màu (chế độ sáng, nền báo cáo)
SURFACE, INK, INK2, INK3, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
MODELS = {   # tên hiển thị -> (màu, hình marker, tiền tố file dự đoán)
    "BiLSTM-CRF (word, 3 seed)": (BLUE, "o", "bilstm-crf-word"),
    "PhoBERT (word, 3 seed)": (VIOLET, "^", "phobert-word"),     # XLM-R (mức âm tiết, 1 seed) chỉ có ở bảng 2: hình lỗi đều ở mức từ
    "Gemini k=5": (ORANGE, "D", "llm-k5-word"),
    "Gemini k=0": (AQUA, "s", "llm-k0-word"),
}
PAPER = False        # True: vẽ hình đúng kích thước in trong báo cáo ACL (cột đơn 3,1 inch, trang đôi 6,3 inch)


def _sup(fig, text: str, **kw) -> None:
    """Tiêu đề chung của hình; bản báo cáo bỏ đi vì đã có chú thích hình trong LaTeX."""
    if not PAPER:
        fig.suptitle(text, **kw)


def _title(ax, text: str) -> None:
    if not PAPER:
        ax.set_title(text)


def sz(w: float, h: float, pw: float, ph: float) -> tuple[float, float]:
    """Kích thước hình: (w, h) cho hình xem trên màn hình, (pw, ph) cho hình trong báo cáo."""
    return (pw, ph) if PAPER else (w, h)


TYPE_NAMES = ["PATIENT_ID", "DATE", "AGE", "GENDER", "TRANSPORTATION", "LOCATION", "NAME", "ORGANIZATION",
              "SYMPTOM_AND_DISEASE", "JOB"]


# ======================================================================================
# 1. Tải dữ liệu từ W&B
# ======================================================================================
def fetch() -> None:
    from dotenv import load_dotenv
    import wandb
    load_dotenv(ROOT / ".env", override=True)
    api = wandb.Api(timeout=120)
    path = f"{os.getenv('WANDB_ENTITY')}/{os.getenv('WANDB_PROJECT', 'vi-ner-phoner')}"
    keep = ("epoch", "train/loss", "val/loss", "train/f1_micro", "val/f1_micro", "val/f1_macro", "epoch_time_s", "epoch_seconds")
    runs = []
    for r in api.runs(path, order="+created_at"):
        bilstm = r.name.startswith("bilstm-crf-") and {"final", "grid1"} & set(r.tags)
        pretrained = r.name.startswith(("phobert-", "xlmr-")) and "final" in r.tags and "test-evaluation" not in r.tags
        if r.state != "finished" or not (bilstm or pretrained):
            continue
        hist = r.history(samples=1000, pandas=False)
        runs.append({
            "name": r.name, "id": r.id, "tags": list(r.tags), "created_at": r.created_at,
            "summary": {k: r.summary.get(k) for k in ("best_epoch", "epochs_run", "stopped_by", "n_params", "mean_epoch_time_s")},
            "history": [{k: row.get(k) for k in keep} for row in hist if row.get("epoch") is not None],
        })
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps(runs, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu {len(runs)} run vào {DATA_FILE}")


def load_runs(tag: str, name: str) -> list[dict]:
    """Các run có tag `tag` và đúng tên cấu hình `name` (không kèm -seed), mới nhất cho mỗi seed."""
    runs = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    by_seed = {}
    for r in runs:
        if tag in r["tags"] and r["name"].rsplit("-seed", 1)[0] == name:
            by_seed[r["name"]] = r              # cùng tên: run sau ghi đè run trước (đã sắp theo thời gian tạo)
    return [by_seed[k] for k in sorted(by_seed)]


# ======================================================================================
# 2. Kiểu dáng chung
# ======================================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID, "axes.linewidth": 1.0,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,       # nhúng phông TrueType (ACL không chấp nhận phông Type 3 ở bản cuối)
    })
    if PAPER:
        plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "axes.linewidth": 0.8, "grid.linewidth": 0.6})
    return plt


def _save(fig, name: str) -> None:
    if PAPER:                                  # bản báo cáo: chỉ ghi PDF vào paper/figures/
        if name in PAPER_FIGURES:
            PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
            fig.savefig(PAPER_FIG_DIR / f"{name}.pdf", bbox_inches="tight")
            (FIG_DIR / "paper_preview").mkdir(parents=True, exist_ok=True)       # PNG để xem nhanh (không đưa vào báo cáo)
            fig.savefig(FIG_DIR / "paper_preview" / f"{name}.png", dpi=220, bbox_inches="tight")
            print(f"  paper/figures/{name}.pdf")
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")     # bản xem nhanh; PDF cho báo cáo nằm ở paper/figures/
    print(f"  reports/figures/{name}.png")


# ======================================================================================
# 3. Hình 1: đường học
# ======================================================================================
def _stack(runs: list[dict], key: str) -> np.ndarray:
    """Ma trận (số seed, số epoch tối đa), NaN ở epoch mà run đã dừng sớm."""
    longest = max(len(r["history"]) for r in runs)
    out = np.full((len(runs), longest), np.nan)
    for i, r in enumerate(runs):
        vals = [row.get(key) for row in r["history"]]
        out[i, :len(vals)] = [np.nan if v is None else v for v in vals]
    return out


def _band(ax, runs, key, color, label, lw=1.9, ls="-"):
    """Đường trung bình qua các seed (chỉ vẽ tới epoch còn >= 2 seed) và dải min-max mờ."""
    m = _stack(runs, key)
    n_alive = np.sum(~np.isnan(m), axis=0)
    cut = int(np.max(np.where(n_alive >= min(2, len(runs)))[0])) + 1
    x = np.arange(1, cut + 1)
    mean = np.nanmean(m[:, :cut], axis=0)
    ax.fill_between(x, np.nanmin(m[:, :cut], axis=0), np.nanmax(m[:, :cut], axis=0), color=color, alpha=0.10, linewidth=0)
    ax.plot(x, mean, color=color, lw=lw, ls=ls, label=label)
    return x, mean


def fig_learning_curves() -> None:
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=sz(8.4, 6.0, 6.3, 4.6), sharex="col")
    for row, (level, name) in enumerate((("word", "bilstm-crf-word"), ("syllable", "bilstm-crf-syllable"))):
        runs = load_runs("final", name)
        ax_loss, ax_f1 = axes[row]
        _band(ax_loss, runs, "train/loss", INK3, "train")
        _band(ax_loss, runs, "val/loss", BLUE, "val")
        ax_loss.set_yscale("log")
        ax_loss.set_ylabel("loss (thang log)")
        ax_loss.set_title(f"Mức {level}: loss")
        _band(ax_f1, runs, "train/f1_micro", INK3, "train")
        x, mean = _band(ax_f1, runs, "val/f1_micro", BLUE, "val")
        ax_f1.set_ylim(0.70, 1.0)
        ax_f1.set_ylabel("micro-F1 (thực thể)")
        ax_f1.set_title(f"Mức {level}: micro-F1")
        # Điểm nhấn: val micro-F1 cao nhất của đường trung bình (đánh dấu + nhãn), có vòng nền để không chìm vào đường.
        k = int(np.nanargmax(mean))
        ax_f1.plot([x[k]], [mean[k]], "o", ms=7, color=BLUE, mec=SURFACE, mew=2, zorder=5)
        ax_f1.annotate(f"đỉnh đường trung bình {mean[k]:.4f}\n(epoch {x[k]})", (x[k], mean[k]), xytext=(0, -34),
                       textcoords="offset points", ha="center", fontsize=8, color=INK2,
                       arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8))
        for ax in (ax_loss, ax_f1):
            ax.set_xlabel("epoch" if row == 1 else "")
        if row == 0:
            ax_f1.legend(loc="lower right", handlelength=1.6)      # train (xám) và val (xanh) dùng chung cho cả bốn ô
    _sup(fig, "BiLSTM-CRF đầy đủ: đường học (trung bình 3 seed, dải = nhỏ nhất đến lớn nhất; "
                 "chỉ vẽ tới epoch còn từ 2 seed)", x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "bilstm_learning_curves")
    plt.close(fig)


def fig_val_curves_all_models() -> None:
    """Val micro-F1 sau mỗi epoch theo thời gian huấn luyện cộng dồn (phút, thang log), mọi run tag final của ba mô hình
    huấn luyện: mỗi đường một seed, chấm = epoch tốt nhất (checkpoint được chấm test)."""
    plt = _plt()
    groups = [("BiLSTM-CRF (từ, 3 seed)", "bilstm-crf-word", BLUE, "o"), ("PhoBERT (từ, 3 seed)", "phobert-word", VIOLET, "^"),
              ("XLM-R (âm tiết, 1 seed)", "xlmr-syllable", INK2, "s")]
    fig, ax = plt.subplots(figsize=sz(7.6, 4.8, 3.1, 3.0))
    for label, name, color, marker in groups:
        runs = load_runs("final", name)
        if not runs:
            raise SystemExit(f"Thiếu run W&B tag final cho {name}: chạy lại python scripts/make_figures.py fetch")
        for i, r in enumerate(runs):
            f1 = np.array([row.get("val/f1_micro") or np.nan for row in r["history"]])
            sec = np.array([row.get("epoch_seconds") or row.get("epoch_time_s") or np.nan for row in r["history"]])
            minutes = np.nancumsum(sec) / 60
            k = int(np.nanargmax(f1))
            ax.plot(minutes, f1, color=color, lw=0.9, alpha=0.75, marker=marker, ms=2 if PAPER else 3, mew=0,
                    label=label if i == 0 else None)
            ax.plot([minutes[k]], [f1[k]], marker=marker, ms=5 if PAPER else 7, color=color, mec=SURFACE, mew=0.8, ls="none", zorder=4)
            if name == "phobert-word" and np.nanmin(f1) < 0.9:
                j = int(np.nanargmin(f1))
                ax.annotate(f"seed {r['name'].split('seed')[1][:2]}, epoch {j + 1}", (minutes[j], f1[j]), xytext=(-4, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=6 if PAPER else 8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("thời gian huấn luyện cộng dồn (phút, thang log)")
    ax.set_ylabel("val micro-F1")
    ax.set_ylim(0.82, 0.96)
    _title(ax, "Val micro-F1 sau mỗi epoch theo thời gian huấn luyện (chấm lớn = epoch tốt nhất)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1 if PAPER else 3, handlelength=1.4)
    fig.tight_layout()
    _save(fig, "val_curves_all_models")
    plt.close(fig)

# ======================================================================================
# 4. Hình 2 và 3: F1 theo loại, cơ cấu lỗi (500 câu test cố định)
# ======================================================================================
def load_models() -> dict:
    """Đọc dự đoán test (500 câu cố định) của từng mô hình, mọi seed; tính sẵn điểm và thống kê lỗi.

    Trả về {nhãn mô hình: {"rows": [rows mỗi seed], "scores": [kết quả compute_f1 mỗi seed], "errors": Summary trung bình seed}}.
    """
    from src.common.errors import analyze, average
    from src.common.predictions import load_predictions
    from src.common.score import PREDICTIONS_DIR, score_rows, select_rows, subset_indices
    subset = subset_indices()
    out = {}
    for label, (_, _, prefix) in MODELS.items():
        files = sorted(PREDICTIONS_DIR.glob(f"{prefix}-seed*_test.jsonl"))
        if not files:
            raise SystemExit(f"Thiếu file dự đoán test cho {prefix} trong {PREDICTIONS_DIR}")
        rows_list = [select_rows(load_predictions(f), subset) for f in files]
        out[label] = {"rows": rows_list, "scores": [score_rows(rows) for rows in rows_list],
                      "errors": average([analyze(rows) for rows in rows_list])}
    return out


def _per_type_and_errors(models: dict):
    f1s = {label: {t: float(np.mean([r["per_type"][t]["f1"] for r in m["scores"]])) for t in TYPE_NAMES}
           for label, m in models.items()}
    first = next(iter(models.values()))["scores"][0]
    support = {t: first["per_type"][t]["support"] for t in TYPE_NAMES}
    errs = {label: m["errors"] for label, m in models.items()}
    return f1s, errs, support


def fig_per_type(f1s, support) -> None:
    plt = _plt()
    order = sorted(TYPE_NAMES, key=lambda t: f1s["BiLSTM-CRF (word, 3 seed)"][t])      # khó nhất ở trên cùng
    fig, ax = plt.subplots(figsize=sz(7.6, 5.0, 3.1, 3.5))
    y = np.arange(len(order))
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    for i, (label, (color, marker, _)) in enumerate(MODELS.items()):
        dodge = ((len(MODELS) - 1) / 2 - i) * 0.2          # xê dịch dọc: các mô hình có điểm gần bằng nhau (ví dụ PATIENT_ID) không che nhau
        ax.plot([f1s[label][t] for t in order], y + dodge, linestyle="none", marker=marker, ms=5 if PAPER else 7, color=color,
                mec=SURFACE, mew=1.2, label=_short_model(label) if PAPER else label, zorder=3)
    ax.set_yticks(y)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_yticklabels([f"{SHORT[t]} ({support[t]})" if PAPER else f"{t}  (n={support[t]})" for t in order])
    ax.set_xlim(0.35, 1.02)
    ax.set_xlabel("F1 mức thực thể, 500 câu test cố định")
    _title(ax, "F1 theo loại thực thể")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, handletextpad=0.3)
    fig.tight_layout()
    _save(fig, "f1_per_type_test500")
    plt.close(fig)


def fig_errors(errs) -> None:
    plt = _plt()
    kinds = [("sai biên", "Sai biên" if PAPER else "Sai ranh giới"), ("nhầm loại", "Nhầm loại"), ("bỏ sót", "Bỏ sót"), ("thừa", "Thừa")]
    directions = [("ngắn hơn", "Đoán ngắn hơn\n(nằm trong thực thể gốc)"), ("dài hơn", "Đoán dài hơn\n(trùm thực thể gốc)"),
                  ("lệch", "Lệch\n(chồng lấn một phần)"), ("tách", "Tách\n(chia gốc thành nhiều)")]
    if PAPER:
        directions = [("ngắn hơn", "Ngắn hơn"), ("dài hơn", "Dài hơn"), ("lệch", "Lệch"), ("tách", "Tách")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=sz(12.4, 4.6, 6.3, 2.5), gridspec_kw={"width_ratios": [1, 1]})
    n_models, width, gap = len(MODELS), 0.16, 0.02
    for axis, items, getter, title, ylabel in (
            (ax, kinds, lambda e, k: e.kinds[k], "Cơ cấu lỗi: LLM đưa thừa nhiều, BiLSTM-CRF bỏ sót nhiều",
             "số thực thể (trên 500 câu test)"),
            (ax2, directions, lambda e, k: e.boundary[k], "Trong các lỗi sai ranh giới: đoán lệch theo hướng nào",
             "số thực thể sai ranh giới")):
        x = np.arange(len(items))
        axis.grid(axis="x", visible=False)
        axis.set_axisbelow(True)
        top = 0
        for i, (label, (color, _, _)) in enumerate(MODELS.items()):
            offset = (i - (n_models - 1) / 2) * (width + gap)
            vals = [getter(errs[label], k) for k, _ in items]
            top = max(top, max(vals))
            axis.bar(x + offset, vals, width=width, color=color, label=_short_model(label) if PAPER else label, zorder=3)
            for xi, v in zip(x + offset, vals):
                axis.text(xi, v + top * 0.012, f"{v:.0f}", ha="center", va="bottom", fontsize=6 if PAPER else 7.8, color=INK2)
        axis.set_ylim(0, top * 1.12)
        axis.set_xticks(x)
        axis.set_xticklabels([name for _, name in items], fontsize=7 if PAPER else 8.2)
        axis.set_ylabel("số thực thể" if PAPER else ylabel)
        axis.set_title(title.split(":")[0] if PAPER else title)
    ax.legend(loc="upper left", handlelength=1.2)
    fig.tight_layout()
    _save(fig, "error_structure_test500")
    plt.close(fig)


# ======================================================================================
# 5. Hình 4: ablation BiLSTM-CRF (val)
# ======================================================================================
ABLATION_ROWS = [   # (nhãn hàng, mức, tag W&B, tên cấu hình); * = lưới 1 (trần 30 epoch), còn lại lưới 2 (trần 50 epoch)
    ("word: đầy đủ (ký tự + CRF)", "word", "final", "bilstm-crf-word"),
    ("word: bỏ nhánh ký tự", "word", "final", "bilstm-crf-word-nochar"),
    ("word: bỏ CRF", "word", "final", "bilstm-crf-word-nocrf"),
    ("word: đầy đủ *", "word", "grid1", "bilstm-crf-word"),
    ("word: đầy đủ + PhoW2V *", "word", "grid1", "bilstm-crf-word-w2v"),
    ("syllable: đầy đủ", "syllable", "final", "bilstm-crf-syllable"),
    ("syllable: đầy đủ *", "syllable", "grid1", "bilstm-crf-syllable"),
    ("syllable: đầy đủ + PhoW2V *", "syllable", "grid1", "bilstm-crf-syllable-w2v"),
]


def _best_val(run: dict) -> float:
    """Val micro-F1 TỐT NHẤT của run = epoch được chọn làm checkpoint. KHÔNG dùng giá trị epoch cuối (summary `val/f1_micro`
    của W&B là epoch cuối, thấp hơn khoảng 0,001-0,004 vì sau khi dừng sớm mô hình đã qua đỉnh)."""
    return max(r["val/f1_micro"] for r in run["history"] if r["val/f1_micro"] is not None)


def fig_ablation() -> None:
    plt = _plt()
    colors = {"word": BLUE, "syllable": ORANGE}
    fig, ax = plt.subplots(figsize=sz(7.8, 5.0, 6.3, 3.3))
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    table = ["| Cấu hình | Số seed | val micro-F1 (trung bình ± độ lệch chuẩn mẫu) |", "|---|---|---|"]
    ypos = np.arange(len(ABLATION_ROWS))[::-1]
    for y, (label, level, tag, name) in zip(ypos, ABLATION_ROWS):
        runs = load_runs(tag, name)
        vals = np.array([_best_val(r) for r in runs])
        mean, std = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)
        c = colors[level]
        ax.plot([mean - std, mean + std], [y, y], color=c, lw=2.0, solid_capstyle="round", zorder=2)
        ax.plot(vals, [y] * len(vals), linestyle="none", marker="o", ms=5, mfc=SURFACE, mec=c, mew=1.3, zorder=3)
        ax.plot([mean], [y], marker="o", ms=9, color=c, mec=SURFACE, mew=2, zorder=4)
        ax.annotate(f"{mean:.4f}", (mean, y), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=8, color=INK2)
        table.append(f"| {label} | {len(vals)} | {mean:.4f} ± {std:.4f} |")
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in ABLATION_ROWS])
    ax.set_xlim(0.920, 0.946)
    ax.set_xlabel("val micro-F1 (điểm lớn = trung bình; chấm rỗng = từng seed; đoạn = ± 1 độ lệch chuẩn)")
    ax.set_ylim(-0.6, len(ABLATION_ROWS) - 0.1)       # chừa chỗ phía trên cho nhãn giá trị của hàng đầu
    _title(ax, "Ablation BiLSTM-CRF (điểm val)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", ms=8, color=BLUE, label="mức word"),
                       Line2D([], [], marker="o", ls="none", ms=8, color=ORANGE, label="mức syllable")],
              loc="lower left", handletextpad=0.3)
    fig.text(0.01, -0.02, "* Lưới 1 (trần 30 epoch); không có dấu * là lưới 2 (trần 50 epoch). So PhoW2V với dòng 'đầy đủ *' cùng lưới.",
             fontsize=7.8, color=INK3, ha="left")
    fig.tight_layout()
    _save(fig, "bilstm_ablation_val")
    plt.close(fig)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "bilstm_ablation_val.md").write_text("\n".join(table) + "\n\n* Lưới 1 (trần 30 epoch); không dấu * là lưới 2 (trần 50 epoch). Điểm val là epoch tốt nhất của từng run.\n", encoding="utf-8")


# ======================================================================================
# 6. Các hình phân tích để trình bày (500 câu test cố định)
# ======================================================================================
KIND_COLORS = {"đúng": "#cfcec9", "sai biên": "#6250d6", "nhầm loại": "#e34948", "bỏ sót": "#eda100"}    # màu theo KIỂU lỗi
KIND_TEXT = {"đúng": INK, "sai biên": "#ffffff", "nhầm loại": "#ffffff", "bỏ sót": INK}
SHORT = {"PATIENT_ID": "PATIENT_ID", "DATE": "DATE", "AGE": "AGE", "GENDER": "GENDER", "TRANSPORTATION": "TRANSPORT.",
         "LOCATION": "LOCATION", "NAME": "NAME", "ORGANIZATION": "ORGANIZ.", "SYMPTOM_AND_DISEASE": "SYMPTOM_DIS.", "JOB": "JOB"}


def _type_order(f1s) -> list[str]:
    return sorted(TYPE_NAMES, key=lambda t: f1s["BiLSTM-CRF (word, 3 seed)"][t])      # khó nhất (BiLSTM-CRF) ở trên cùng


def _short_model(label: str) -> str:
    return label.replace(" (word, 3 seed)", "")


def fig_precision_recall(models, f1s) -> None:
    """Mỗi mô hình một ô: precision (rỗng) và recall (đặc) theo loại, nối bằng đoạn thẳng. Đoạn nghiêng cho biết kiểu sai chính."""
    plt = _plt()
    order = _type_order(f1s)
    fig, axes = plt.subplots(1, len(MODELS), figsize=sz(16.0, 4.6, 6.3, 2.9), sharey=True)
    y = np.arange(len(order))
    for ax, (label, (color, marker, _)) in zip(axes, MODELS.items()):
        pr = {k: np.array([[s["per_type"][t][k] for t in order] for s in models[label]["scores"]]).mean(axis=0)
              for k in ("precision", "recall")}
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        for yy, p, r in zip(y, pr["precision"], pr["recall"]):
            ax.plot([p, r], [yy, yy], color=color, lw=2.0, alpha=0.45, solid_capstyle="round", zorder=2)
        ax.plot(pr["precision"], y, linestyle="none", marker=marker, ms=7.5, mfc=SURFACE, mec=color, mew=1.6, zorder=3, label="precision")
        ax.plot(pr["recall"], y, linestyle="none", marker=marker, ms=7.5, color=color, mec=SURFACE, mew=1.0, zorder=4, label="recall")
        ax.set_xlim(0.2, 1.02)
        ax.set_title(_short_model(label))
        ax.set_xlabel("điểm mức thực thể")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="none", ms=8, mfc=SURFACE, mec=INK2, mew=1.6, label="precision (rỗng)"),
                        Line2D([], [], marker="o", ls="none", ms=8, color=INK2, label="recall (đặc)")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01), handletextpad=0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([SHORT[t] for t in order] if PAPER else order)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    _sup(fig, "Precision (rỗng) và recall (đặc) theo loại: đoạn nối nghiêng sang trái = đoán thừa nhiều, sang phải = bỏ sót nhiều",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    _save(fig, "precision_recall_per_type_test500")
    plt.close(fig)


def fig_outcome_by_type(models, f1s) -> None:
    """Số phận của mọi thực thể GỐC theo loại: đúng / sai ranh giới / nhầm loại / bỏ sót (phần trăm của loại đó)."""
    plt = _plt()
    order = _type_order(f1s)
    kinds = list(KIND_COLORS)
    fig, axes = plt.subplots(1, len(MODELS), figsize=sz(16.0, 4.8, 6.3, 3.0), sharey=True)
    y = np.arange(len(order))
    for ax, (label, m) in zip(axes, models.items()):
        e = m["errors"]
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        left = np.zeros(len(order))
        totals = np.array([sum(e.per_gold_type[t][k] for k in kinds) for t in order])
        for k in kinds:
            share = np.array([e.per_gold_type[t][k] for t in order]) / totals * 100
            ax.barh(y, share, left=left, height=0.62, color=KIND_COLORS[k], edgecolor=SURFACE, linewidth=1.2, label=k.capitalize(), zorder=3)
            for yy, l, s in zip(y, left, share):
                if s >= 7:
                    ax.text(l + s / 2, yy, f"{s:.0f}", ha="center", va="center", fontsize=7.8, color=KIND_TEXT[k])
            left += share
        ax.set_xlim(0, 100)
        ax.set_title(_short_model(label))
        ax.set_xlabel("% của loại" if PAPER else "% thực thể gốc của loại đó")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{SHORT[t] if PAPER else t}  (n={int(round(n))})" for t, n in zip(order, np.array([sum(next(iter(models.values()))['errors'].per_gold_type[t][k] for k in kinds) for t in order]))])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), handlelength=1.2)
    _sup(fig, "Mỗi thực thể gốc được xử lý ra sao, theo loại (phần trăm; không gồm đoán thừa, xem ma trận nhầm lẫn)",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    _save(fig, "outcome_by_type_test500")
    plt.close(fig)


def fig_confusion(models, f1s) -> None:
    """Ma trận lỗi giữa các loại (không tính đúng): hàng = loại gốc, cột = loại dự đoán.
    Cột cuối 'không đoán' = bỏ sót; hàng cuối 'không có gốc' = đoán thừa. Sai ranh giới không nằm ở hình này."""
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#fcfcfb", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    types = TYPE_NAMES
    n = len(types)
    mats = {}
    for label, m in models.items():
        e = m["errors"]
        mat = np.zeros((n + 1, n + 1))
        for (g, p), v in e.confusions.items():
            mat[types.index(g), types.index(p)] = v
        for t in types:
            mat[types.index(t), n] = e.per_gold_type.get(t, {}).get("bỏ sót", 0)
            mat[n, types.index(t)] = e.extra_by_type.get(t, 0)
        mats[label] = mat
    vmax = max(m.max() for m in mats.values())
    ncol = 2 if PAPER else len(MODELS)          # bản báo cáo: lưới 2 x 2 để ma trận không quá nhỏ
    nrow = -(-len(MODELS) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=sz(19.0, 5.9, 6.3, 5.6), sharey=True, sharex=True, squeeze=False)
    axes = axes.ravel()
    names = [SHORT[t] for t in types]
    for ax, (label, mat) in zip(axes, mats.items()):
        ax.grid(False)
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="equal")
        for i in range(n + 1):
            for j in range(n + 1):
                if i < n and j < n and i == j:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor=GRID, lw=0))    # đường chéo = đúng, không tính
                elif mat[i, j] >= 0.5:
                    ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=5.5 if PAPER else 8,
                            color="#ffffff" if mat[i, j] > vmax * 0.5 else INK)
        ax.set_xticks(range(n + 1))
        ax.set_xticklabels(names + ["(không đoán)"], rotation=55, ha="right", fontsize=5.5 if PAPER else 8)
        ax.set_yticks(range(n + 1))
        ax.set_yticklabels(names + ["(không có gốc)"], fontsize=5.5 if PAPER else 8)
        ax.axhline(n - 0.5, color=INK3, lw=0.8)
        ax.axvline(n - 0.5, color=INK3, lw=0.8)
        ax.set_title(_short_model(label))
        if ax in axes[-ncol:]:
            ax.set_xlabel("loại DỰ ĐOÁN")
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[::ncol]:
        ax.set_ylabel("loại GỐC")
    _sup(fig, "Nhầm lẫn giữa các loại (số thực thể, 500 câu test; trung bình các seed với BiLSTM-CRF và PhoBERT). Cột cuối = bỏ sót, hàng cuối = đoán thừa; "
                 "đường chéo gạch = đúng, không tính",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "confusion_types_test500")
    plt.close(fig)


def _ranks(a: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(a)).astype(float)


def fig_f1_vs_frequency(f1s) -> None:
    """F1 từng loại theo số thực thể của loại đó trong tập train (thang log): loại hiếm có khó hơn không?"""
    from src.common.data import bio_spans, load_split
    from collections import Counter
    plt = _plt()
    freq = Counter(t for _, g in load_split("train", "word") for t, _, _ in bio_spans(g))
    fig, ax = plt.subplots(figsize=sz(8.0, 5.4, 6.3, 3.4))
    xs = np.array([freq[t] for t in TYPE_NAMES], dtype=float)
    for label, (color, marker, _) in MODELS.items():
        ys = np.array([f1s[label][t] for t in TYPE_NAMES])
        rho = np.corrcoef(_ranks(xs), _ranks(ys))[0, 1]
        ax.plot(xs, ys, linestyle="none", marker=marker, ms=8, color=color, mec=SURFACE, mew=1.2, zorder=3,
                label=f"{_short_model(label)}  (Spearman ρ = {rho:+.2f})")
    ref = f1s["BiLSTM-CRF (word, 3 seed)"]
    offsets = {"JOB": (9, 2, "left"), "TRANSPORTATION": (0, -17, "center"), "NAME": (0, 10, "center"), "GENDER": (0, 10, "center"),
               "AGE": (0, 10, "center"), "ORGANIZATION": (0, 10, "center"), "SYMPTOM_AND_DISEASE": (10, 2, "left"),
               "DATE": (-7, 6, "right"), "PATIENT_ID": (0, 11, "center"), "LOCATION": (0, 10, "center")}
    for t in TYPE_NAMES:
        dx, dy, ha = offsets[t]
        if PAPER and t == "GENDER":
            dx, ha = -3, "right"
        if PAPER and t == "AGE":
            dx, ha = 3, "left"
        ax.annotate(SHORT[t] if PAPER else t, (freq[t], ref[t]), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, color=INK2, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([200, 500, 1000, 2000, 5000])
    ax.set_xticklabels(["200", "500", "1000", "2000", "5000"])
    ax.minorticks_off()
    ax.set_xlim(150, 8000)
    ax.set_ylim(0.38, 1.06)
    ax.set_xlabel("số thực thể của loại đó trong tập train (thang log)")
    ax.set_ylabel("F1 mức thực thể, 500 câu test")
    _title(ax, "F1 theo tần suất trong tập train (nhãn loại đặt cạnh điểm BiLSTM-CRF)")
    ax.legend(loc="lower right", handletextpad=0.3)
    fig.tight_layout()
    _save(fig, "f1_vs_train_frequency")
    plt.close(fig)


def fig_recall_by_length(models) -> None:
    """Tỉ lệ thực thể gốc được đoán ĐÚNG hoàn toàn (nghĩa là recall chuẩn nghiêm) theo độ dài thực thể gốc (số từ)."""
    from src.common.errors import classify_sentence
    plt = _plt()
    bins = [(1, "1 từ"), (2, "2 từ"), (3, "3 từ"), (4, "4 từ"), (5, "5 từ trở lên")]

    def which(length: int) -> int:
        return min(length, 5) - 1
    fig, ax = plt.subplots(figsize=sz(7.8, 4.6, 3.1, 2.7))
    counts = np.zeros(len(bins))
    table = ["| Mô hình | " + " | ".join(b for _, b in bins) + " |", "|---|" + "---|" * len(bins)]
    x = np.arange(len(bins))
    for i, (label, (color, marker, _)) in enumerate(MODELS.items()):
        per_seed = []
        for rows in models[label]["rows"]:
            ok, tot = np.zeros(len(bins)), np.zeros(len(bins))
            for r in rows:
                items, _ = classify_sentence(r["gold"], r["pred"])
                for it in items:
                    if it.kind == "thừa":
                        continue
                    b = which(it.gold[2] - it.gold[1])
                    tot[b] += 1
                    ok[b] += it.kind == "đúng"
            per_seed.append(ok / np.maximum(tot, 1))
            counts = tot
        mean = np.mean(per_seed, axis=0)
        ax.plot(x + (i - 1) * 0.0, mean, color=color, lw=1.6, alpha=0.8, zorder=2)
        ax.plot(x, mean, linestyle="none", marker=marker, ms=8, color=color, mec=SURFACE, mew=1.2, zorder=3, label=_short_model(label))
        table.append(f"| {_short_model(label)} | " + " | ".join(f"{v:.3f}" for v in mean) + " |")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={int(c)})" for (_, b), c in zip(bins, counts)])
    ax.set_ylim(0.5, 1.02)
    ax.set_xlim(-0.4, len(bins) - 0.6)
    ax.set_ylabel("tỉ lệ thực thể gốc đoán đúng trọn vẹn")
    ax.set_xlabel("độ dài thực thể gốc (số từ), 500 câu test")
    _title(ax, "Thực thể càng dài càng khó đoán đúng ranh giới")
    ax.legend(loc="lower left", handletextpad=0.3)
    fig.tight_layout()
    _save(fig, "recall_by_entity_length")
    plt.close(fig)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / "recall_by_entity_length.md").write_text("\n".join(table) + "\n\n" + "n = " + ", ".join(
        f"{b}: {int(c)}" for (_, b), c in zip(bins, counts)) + "\n", encoding="utf-8")


# ======================================================================================
def main() -> None:
    p = argparse.ArgumentParser(description="Vẽ biểu đồ cho báo cáo")
    p.add_argument("cmd", choices=["fetch", "plot"])
    p.add_argument("--paper", action="store_true", help="plot: vẽ đúng kích thước in của báo cáo ACL, chỉ ghi PDF vào paper/figures/")
    args = p.parse_args()
    global PAPER
    PAPER = args.paper
    if args.cmd == "fetch":
        fetch()
        return
    if not DATA_FILE.exists():
        raise SystemExit(f"Chưa có {DATA_FILE}. Chạy trước: python scripts/make_figures.py fetch")
    print("Đang vẽ:")
    fig_learning_curves()
    fig_val_curves_all_models()
    models = load_models()
    f1s, errs, support = _per_type_and_errors(models)
    fig_per_type(f1s, support)
    fig_errors(errs)
    fig_ablation()
    fig_precision_recall(models, f1s)
    fig_outcome_by_type(models, f1s)
    fig_confusion(models, f1s)
    fig_f1_vs_frequency(f1s)
    fig_recall_by_length(models)


if __name__ == "__main__":
    main()
