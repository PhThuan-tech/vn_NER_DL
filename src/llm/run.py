"""Chạy NER few-shot bằng Gemini trên một tập câu, lưu dự đoán và số liệu theo định dạng chung của nhóm.

Chạy từ THƯ MỤC GỐC repo (dùng `python -m`):

    # Pilot trên val (không chạm test): 40 câu, k=5 rồi k=0
    python -m src.llm.run --split dev --n 40 --k 5
    python -m src.llm.run --split dev --n 40 --k 0
    # Chạy chính thức trên 500 câu test cố định (chỉ khi prompt đã chốt xong!)
    python -m src.llm.run --split test --k 5 --wandb
    python -m src.llm.run --split test --k 0 --wandb

Thiết kế để an toàn với hạn mức thấp (khoảng 500 lượt/ngày) và với việc chương trình bị ngắt:
- MỖI câu xong là ghi ngay vào `results/llm/<run>_raw.jsonl`. Chạy lại cùng lệnh sẽ BỎ QUA các câu đã có, không gọi lại.
- Hết hạn mức ngày (hoặc chạm `--daily-budget` lượt) thì dừng sạch và in cách chạy tiếp; không đốt lượt vào thử lại.
- Chỉ khi đủ mọi câu mới chấm điểm và ghi `results/predictions/<run>_<val|test>.jsonl` và `results/metrics/<run>_<...>.json`.
- `<run>_meta.json` lưu mô hình, prompt (băm), ví dụ few-shot và danh sách câu; đổi bất kỳ thứ nào thì không được chạy
  tiếp trên cache cũ (tránh trộn kết quả của hai prompt khác nhau), trừ khi thêm `--restart`.
- Tập test chỉ được chấm một lần cho mỗi run (như evaluate.py của BiLSTM-CRF): nếu đã có file dự đoán test thì từ chối,
  trừ khi thêm `--force`. Prompt phải được chốt bằng pilot trên val TRƯỚC khi chạy test.
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

from src.common.data import ROOT_DIR, TEST_SUBSET_PATH, load_split
from src.common.metrics import compute_f1, flatten_metrics, format_report
from src.common.predictions import save_predictions
from src.llm.client import REQUEST_LOG, FatalAPIError, GeminiClient, QuotaExhausted, requests_today
from src.llm.parse import align_entities, parse_llm_output
from src.llm.prompt import PROMPT_VERSION, RESPONSE_SCHEMA, build_system_prompt, build_user_prompt, select_fewshot


def build_run_name(k: int, level: str, seed: int, split: str, n: int | None, tag: str = "", sample_seed: int = 0) -> str:
    """Tên run theo quy ước nhóm: `llm-k5-word-seed42` (test); pilot trên val thêm `-dev40` để không lẫn với run chính.

    `tag` (ví dụ "v2" = phiên bản prompt) chèn trước `-seed`; `sample_seed` khác 0 thêm `s<số>` cho mẫu val khác (kiểm tra
    prompt đã sửa trên câu CHƯA dùng để sửa prompt).
    """
    base = f"llm-k{k}-{level}"
    if split != "test":
        base += f"-dev{n}" + (f"s{sample_seed}" if sample_seed else "")
    return base + (f"-{tag}" if tag else "") + f"-seed{seed}"


def select_indices(split: str, n_sentences: int, n: int | None, sample_seed: int = 0) -> list[int]:
    """Chọn câu cần chạy. Test: đúng 500 câu cố định chung của nhóm. Dev: n câu lấy mẫu cố định theo `sample_seed`."""
    if split == "test":
        with open(TEST_SUBSET_PATH, encoding="utf-8") as f:
            return list(json.load(f)["indices"])
    return sorted(random.Random(sample_seed).sample(range(n_sentences), n))


def _sha1(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _read_cache(path: Path) -> dict[int, dict]:
    cache: dict[int, dict] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cache[rec["idx"]] = rec
    return cache


def run_experiment(*, split: str, level: str = "word", k: int = 5, seed: int = 42, n: int | None = 40, client,
                   tag: str = "", sample_seed: int = 0, results_dir: Path | None = None, daily_budget: int | None = 450, request_log: Path = REQUEST_LOG,
                   price_in: float = 0.0, price_out: float = 0.0, force: bool = False, restart: bool = False,
                   wandb_init=None, log=print) -> dict:
    """Chạy (hoặc chạy tiếp) một thí nghiệm. Trả về dict có `complete` (đã đủ câu và đã chấm điểm hay chưa).

    `client` cần có `generate(user_prompt, system, json_schema) -> CallResult` (xem client.py); tách ra để test bằng bản giả.
    `wandb_init` là hàm không tham số trả về một run W&B; chỉ được gọi khi đã đủ câu và đã chấm điểm (không tạo run rỗng
    khi chương trình dừng giữa chừng).
    """
    results_dir = Path(results_dir) if results_dir else ROOT_DIR / "results"
    split_name = "val" if split == "dev" else "test"
    run_name = build_run_name(k, level, seed, split, n, tag, sample_seed)
    llm_dir = results_dir / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    raw_path, meta_path = llm_dir / f"{run_name}_raw.jsonl", llm_dir / f"{run_name}_meta.json"
    pred_path = results_dir / "predictions" / f"{run_name}_{split_name}.jsonl"
    metrics_path = results_dir / "metrics" / f"{run_name}_{split_name}.json"

    if split == "test" and pred_path.exists() and not force:
        raise SystemExit(f"Đã có kết quả test cho run này ({pred_path}). Chấm test lại làm mất ý nghĩa của tập test; "
                         f"nếu thật sự cần thì thêm --force.")

    data = load_split(split, level)
    indices = select_indices(split, len(data), n, sample_seed)
    sentences = [data[i] for i in indices]
    train = load_split("train", level)
    shot_idx = select_fewshot(train, k, seed)
    examples = [train[i] for i in shot_idx]
    system = build_system_prompt()

    # ---- Siêu dữ liệu: chống trộn kết quả của hai cấu hình khác nhau trên cùng một cache
    meta = {"run": run_name, "model": getattr(client, "model", None), "k": k, "seed": seed, "level": level, "split": split,
            "fewshot_indices": shot_idx, "prompt_version": PROMPT_VERSION, "prompt_sha1": _sha1(system, shot_idx), "indices_sha1": _sha1(indices),
            "n_sentences": len(indices)}
    if restart:
        raw_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        changed = [key for key in ("model", "k", "seed", "level", "split", "prompt_sha1", "indices_sha1") if old.get(key) != meta[key]]
        if changed:
            raise SystemExit(f"Cache cũ của run {run_name} khác cấu hình hiện tại ở: {changed}. Trộn kết quả sẽ làm số liệu sai; "
                             f"nếu muốn bắt đầu lại thì thêm --restart.")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (llm_dir / f"{run_name}_fewshot.json").write_text(
        json.dumps([{"train_idx": i, "tokens": train[i][0], "tags": train[i][1]} for i in shot_idx], ensure_ascii=False, indent=2),
        encoding="utf-8")

    cache = _read_cache(raw_path)
    pending = [i for i in indices if i not in cache]
    log(f"[{run_name}] {len(indices)} câu: đã có {len(indices) - len(pending)}, còn {len(pending)} | "
        f"lượt đã dùng hôm nay (cục bộ): {requests_today(request_log)}")

    # ---- Gọi API, ghi từng câu ngay khi xong
    stopped = None
    with open(raw_path, "a", encoding="utf-8") as raw_f:
        for done, idx in enumerate(pending, 1):
            if daily_budget and requests_today(request_log) >= daily_budget:
                stopped = f"đã chạm ngân sách {daily_budget} lượt/ngày (--daily-budget)"
                break
            try:
                res = client.generate(build_user_prompt(data[idx][0], examples), system, RESPONSE_SCHEMA)
            except QuotaExhausted as e:
                stopped = f"hết hạn mức ngày của API: {str(e)[:200]}"
                break
            except FatalAPIError as e:
                raise SystemExit(f"Lỗi không thử lại được, dừng (các câu đã xong vẫn được giữ): {e}")
            rec = {"idx": idx, "text": res.text or "", "prompt_tokens": res.prompt_tokens,
                   "output_tokens": res.output_tokens, "latency_s": res.latency_s}
            raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            raw_f.flush()
            cache[idx] = rec
            if done % 10 == 0 or done == len(pending):
                log(f"  {done}/{len(pending)} câu | {res.latency_s:.1f}s | token {res.prompt_tokens}+{res.output_tokens}")

    if stopped:
        remaining = len([i for i in indices if i not in cache])
        log(f"\nDỪNG: {stopped}.\nCòn {remaining}/{len(indices)} câu. Chạy lại ĐÚNG lệnh này khi hạn mức được đặt lại "
            f"để chạy tiếp (các câu đã xong không bị gọi lại).")
        return {"complete": False, "run": run_name, "remaining": remaining, "stopped": stopped}

    # ---- Chấm điểm (đã đủ mọi câu)
    y_true, y_pred = [], []
    stats = {"n_sentences": len(indices), "json_fail": 0, "n_pred_entities": 0, "n_matched": 0, "n_snapped": 0,
             "n_unmatched": 0, "n_dropped_items": 0, "unmatched_examples": []}
    for idx, (tokens, gold) in zip(indices, sentences):
        parsed = parse_llm_output(cache[idx]["text"])
        tags, report = align_entities(tokens, parsed.entities)
        y_true.append(gold)
        y_pred.append(tags)
        stats["json_fail"] += 0 if parsed.json_ok else 1
        stats["n_pred_entities"] += report.n_pred
        stats["n_matched"] += report.n_matched
        stats["n_snapped"] += report.n_snapped
        stats["n_unmatched"] += len(report.unmatched)
        stats["n_dropped_items"] += len(parsed.dropped)
        if report.unmatched and len(stats["unmatched_examples"]) < 10:
            stats["unmatched_examples"].append({"idx": idx, **report.unmatched[0]})
    result = compute_f1(y_true, y_pred)

    recs = [cache[i] for i in indices]
    tok_in = sum(r["prompt_tokens"] or 0 for r in recs)
    tok_out = sum(r["output_tokens"] or 0 for r in recs)
    stats.update(model=meta["model"], k=k, tokens_in=tok_in, tokens_out=tok_out,
                 mean_tokens_in=round(tok_in / len(recs), 1), mean_tokens_out=round(tok_out / len(recs), 1),
                 mean_latency_s=round(sum(r["latency_s"] or 0 for r in recs) / len(recs), 3),
                 est_cost_usd=round(tok_in / 1e6 * price_in + tok_out / 1e6 * price_out, 6))

    save_predictions(pred_path, sentences, y_pred, indices=indices)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (llm_dir / f"{run_name}_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n" + format_report(result))
    log(f"json_fail={stats['json_fail']} | thực thể LLM: {stats['n_pred_entities']} (khớp {stats['n_matched']}, "
        f"lệch ranh giới {stats['n_snapped']}, không khớp {stats['n_unmatched']}) | token/câu "
        f"{stats['mean_tokens_in']}+{stats['mean_tokens_out']} | {stats['mean_latency_s']}s/câu\nĐã lưu: {pred_path}")
    if wandb_init is not None:
        wandb_run = wandb_init()
        wandb_run.log(flatten_metrics(result, split_name))
        wandb_run.summary.update({**flatten_metrics(result, split_name), **{f"llm/{key}": val for key, val in stats.items()
                                                                          if isinstance(val, (int, float, str))}})
        wandb_run.finish()
    return {"complete": True, "run": run_name, "result": result, "stats": stats, "pred_path": str(pred_path)}


def main() -> None:
    p = argparse.ArgumentParser(description="NER few-shot bằng Gemini (pilot trên val hoặc chạy chính thức trên 500 câu test)")
    p.add_argument("--split", choices=["dev", "test"], default="dev", help="dev = pilot (n câu lấy mẫu cố định); test = 500 câu test cố định")
    p.add_argument("--n", type=int, default=40, help="số câu pilot khi --split dev (bỏ qua khi test)")
    p.add_argument("--k", type=int, default=5, help="số ví dụ few-shot (0 = zero-shot)")
    p.add_argument("--tag", default="", help="hậu tố tên run, ví dụ v2 (để giữ kết quả của prompt cũ, không đụng cache cũ)")
    p.add_argument("--sample-seed", type=int, default=0, help="seed chọn n câu pilot trên val (đổi để thử trên câu khác)")
    p.add_argument("--level", choices=["word", "syllable"], default="word")
    p.add_argument("--seed", type=int, default=42, help="seed chọn ví dụ few-shot")
    p.add_argument("--model", default=None, help="mặc định lấy GEMINI_MODEL trong .env")
    p.add_argument("--rpm", type=float, default=13.0, help="số lượt/phút tối đa (hạn mức hiện tại: 15; để dư một chút)")
    p.add_argument("--daily-budget", type=int, default=450, help="dừng khi số lượt trong ngày hạn mức đạt mức này (hạn mức: 500; 0 = tắt)")
    p.add_argument("--price-in", type=float, default=0.0, help="giá USD cho 1 triệu token vào (để ước chi phí; 0 nếu miễn phí)")
    p.add_argument("--price-out", type=float, default=0.0, help="giá USD cho 1 triệu token ra")
    p.add_argument("--wandb", action="store_true", help="log kết quả lên W&B")
    p.add_argument("--force", action="store_true", help="cho phép chấm test lại dù đã có kết quả test của run này")
    p.add_argument("--restart", action="store_true", help="bỏ cache cũ của run này và gọi lại từ đầu")
    args = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env", override=True)
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model = (args.model or os.getenv("GEMINI_MODEL") or "").strip()
    if not api_key or not model:
        raise SystemExit("Thiếu GEMINI_API_KEY hoặc GEMINI_MODEL (đặt trong .env, không commit).")

    run_name = build_run_name(args.k, args.level, args.seed, args.split, args.n, args.tag, args.sample_seed)
    client = GeminiClient(api_key, model, rpm=args.rpm, tag=run_name)
    def wandb_init():
        import wandb
        return wandb.init(project=os.getenv("WANDB_PROJECT", "vi-ner-phoner"), entity=os.getenv("WANDB_ENTITY") or None,
                          name=run_name, tags=["llm", f"k{args.k}", args.level, "gemini"] + (["pilot"] if args.split == "dev" else ["final"]),
                          config={**vars(args), "model": model, "run": run_name, "prompt_version": PROMPT_VERSION})

    t0 = time.time()
    out = run_experiment(split=args.split, level=args.level, k=args.k, seed=args.seed, n=args.n, client=client,
                         tag=args.tag, sample_seed=args.sample_seed, daily_budget=args.daily_budget or None, price_in=args.price_in, price_out=args.price_out,
                         force=args.force, restart=args.restart, wandb_init=wandb_init if args.wandb else None)
    print(f"Xong sau {time.time() - t0:.0f} giây (hoàn tất: {out['complete']}).")


if __name__ == "__main__":
    main()
