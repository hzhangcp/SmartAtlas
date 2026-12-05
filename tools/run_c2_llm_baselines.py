#!/usr/bin/env python
"""C-2 基线链第 1/3 档：本地 Qwen3-8B 基线测量（审计 §6.5）。

第 1 档 base+强 prompt：v1 语料同格式 prompt（system+instruction+input），
  greedy 单次生成。
第 3 档 推理时验证/重采样：同 prompt，temp=0.7 采 k=4 个候选，
  推理时验证器 = 声称对 ⊆ 事实清单（in-fact-list 成员判定）——部署口径
  （事实来自后端 mask，推理时可用）；对本测试集它与银标准核验等价：
  事实清单由银标准派生，清单内声称必真；清单外声称另用银标准 mask 核验。
  选第一个全合规候选；全不合规则选违规最少者（记录违规数）。

模型口径：Qwen3-8B，bnb 4-bit 加载——与 C-3 QLoRA 训练底座同量化，
保证基线链与 SFT 臂可比（显存限制：与同事训练+TS 推理共享 A100）。

输出：results/c2_llm_baseline_qwen3-8b.jsonl（逐层追加，断点续跑）
     results/c2_llm_baseline_qwen3-8b_summary.json（聚合 + 难度分层）
运行：medllm env（transformers 5.6.0 + bnb）
  PYTHONPATH=. HF_HUB_OFFLINE=1 python \
      tools/run_c2_llm_baselines.py [--rung 1|3|both] [--limit N]
C-3 评估模式（同一骨架，保证 SFT vs 基线严格同口径）：
  ... tools/run_c2_llm_baselines.py --model-id Qwen/Qwen3-8B \
      --adapter medllm_exp/runs/c3_sft_8b_full --tag c3_sft_8b_full
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

V1 = Path("data/sft_corpus/v1")
DEFAULT_MODEL = "Qwen/Qwen3-8B"
K_SAMPLES = 4
MAX_NEW = 2048  # 初版 900 导致 hard 层 37/43 截断（中位恰 900），2026-10-12 上调重跑

# 强 prompt 的输出格式节：v3 API 臂靠 response_format=json_schema 强制结构化，
# 本地模型无此机制，故在 prompt 中显式声明同一 schema（与 SFT 训练目标格式一致）。
FORMAT_SUFFIX = (
    "\n输出格式：严格输出一个 JSON 对象（除此之外不要输出任何文字、"
    "不要使用 Markdown 围栏），结构为：\n"
    '{"slice_summary": "本层面整体讲解（一句话）", '
    '"structures": [{"name": "结构名（必须与清单一致）", '
    '"adjacent_to": ["毗邻结构名"], "spatial_note": "方位描述", '
    '"teaching_note": "教学要点"}]}')


def parse_input_facts(input_text: str):
    lines = input_text.split("\n")
    return json.loads(lines[1]), json.loads(lines[3])


def extract_json(text: str):
    """从模型输出提取 JSON（容忍 ```json 围栏与首尾杂文本）。"""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) and "structures" in d else None


def claimed_pairs(parsed: dict) -> set:
    out = set()
    for s in parsed.get("structures", []):
        if not isinstance(s, dict):
            continue
        src = s.get("name")
        if not isinstance(src, str) or not src.strip():
            continue  # 模型偶发 name=null 或空名，计入解析瑕疵但不计入声称
        for d in s.get("adjacent_to") or []:
            if isinstance(d, str) and d.strip() and d != src:
                out.add(tuple(sorted((src, d))))
    return out


def generate(model, tok, system, user, temperature, max_new=MAX_NEW):
    return generate_batch(model, tok, [(system, user)], temperature,
                          max_new)[0]


def generate_batch(model, tok, items, temperature, max_new=MAX_NEW):
    """批量生成（左填充）。items = [(system, user), ...]。
    greedy 下与逐条生成数值上近似等价（padding 引入的浮点差异不改变
    greedy 语义的判读，已用小样本对照验证）。"""
    import torch
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    msgs = [[{"role": "system", "content": s}, {"role": "user", "content": u}]
            for s, u in items]
    try:
        batch = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True,
                                        padding=True,
                                        enable_thinking=False).to(model.device)
    except TypeError:
        # 非 Qwen 模型（Mistral/Llama 等）模板无 enable_thinking 参数
        batch = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True,
                                        padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **batch, max_new_tokens=max_new,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.8 if temperature > 0 else None,
            top_k=20 if temperature > 0 else None,
            pad_token_id=tok.eos_token_id)
    texts = []
    for i in range(len(items)):
        n_in = batch["input_ids"].shape[1]
        texts.append(tok.decode(out[i][n_in:], skip_special_tokens=True))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="both", choices=["1", "3", "both"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter 路径（C-3 SFT 评估）；与 --model-id 的基座合并")
    ap.add_argument("--tag", default=None,  # 缺省 = baseline_qwen3-8b（保留既有文件名）
                    help="输出文件名标签（默认基线 qwen3-8b）")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="rung1 greedy 批量大小（左填充；>1 显著提速）")
    ap.add_argument("--corpus-dir", default=str(V1),
                    help="语料目录（默认胸部 v1；腹盆零样本用 data/sft_corpus/v1_ap）")
    ap.add_argument("--split", default="test",
                    choices=["train", "val", "test", "all"],
                    help="评测哪个划分（默认 test；DPO 收获用 train；"
                         "all=全部层——仅限 OOD 零样本评测，模型未见过该部位）")
    args = ap.parse_args()

    tag = args.tag or "baseline_qwen3-8b"
    out_path = Path(f"results/c2_llm_{tag}.jsonl")
    global OUT, SUMMARY, MODEL_ID
    OUT, SUMMARY = out_path, Path(f"results/c2_llm_{tag}_summary.json")
    MODEL_ID = args.model_id

    corpus = Path(args.corpus_dir)
    if args.split == "all":
        # OOD 零样本评测专用：三个划分文件顺序拼接（audit 同步拼接）
        test_rows, test_meta = [], []
        for sp in ("train", "val", "test"):
            test_rows.extend(json.loads((corpus / f"{sp}.json").read_text()))
    else:
        test_rows = json.loads((corpus / f"{args.split}.json").read_text())
    audit = [json.loads(l) for l in open(corpus / "_audit.jsonl")]
    if args.split == "all":
        test_meta = [a for sp in ("train", "val", "test")
                     for a in audit if a["split"] == sp]
    else:
        test_meta = [a for a in audit if a["split"] == args.split]
    assert len(test_rows) == len(test_meta)
    if args.limit:
        test_rows, test_meta = test_rows[:args.limit], test_meta[:args.limit]

    done = set()
    if OUT.exists():
        for l in open(OUT):
            d = json.loads(l)
            done.add((d["case"], d["slice"]))
    print(f"{len(test_rows)} layers, {len(done)} cached")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="cuda",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16))
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"adapter loaded: {args.adapter}")
    model.eval()
    print(f"model loaded in {time.time() - t0:.0f}s, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G")

    n_done = len(done)
    pending = [(row, meta) for row, meta in zip(test_rows, test_meta)
               if (meta["case"], meta["slice"]) not in done]
    B = args.batch_size
    with open(OUT, "a", encoding="utf-8") as fout:
        for c0 in range(0, len(pending), B):
            chunk = pending[c0:c0 + B]
            users = [row["instruction"] + "\n" + row["input"] + FORMAT_SUFFIX
                     for row, _ in chunk]
            # ---- 第 1 档：greedy（批量） ----
            rung1_texts = None
            if args.rung in ("1", "both"):
                t1 = time.time()
                rung1_texts = generate_batch(
                    model, tok, [(row["system"], u) for (row, _), u
                                 in zip(chunk, users)], 0.0)
                chunk_secs = time.time() - t1
            for (row, meta), user, ri in zip(
                    chunk, users,
                    range(len(chunk))):
                names, pairs = parse_input_facts(row["input"])
                fact_set = {tuple(sorted(p)) for p in pairs}
                rec = {**meta, "model": MODEL_ID, "adapter": args.adapter,
                       "quant": "bnb-4bit"}

                if rung1_texts is not None:
                    text = rung1_texts[ri]
                    parsed = extract_json(text)
                    claims = claimed_pairs(parsed) if parsed else set()
                    rec["rung1"] = {
                        "parse_ok": parsed is not None,
                        "n_claimed": len(claims),
                        "n_in_fact": sum(1 for c in claims if c in fact_set),
                        "n_new_tokens": len(tok(text).input_ids),
                        "gen_seconds": round(chunk_secs / len(chunk), 1),
                        "batched": B > 1,
                        "raw_text": text,
                    }

                # ---- 第 3 档：采样 + 推理时验证器筛选（逐层，首个合规即停） ----
                if args.rung in ("3", "both"):
                    cands = []
                    t1 = time.time()
                    chosen = None
                    for _ in range(K_SAMPLES):
                        text = generate(model, tok, row["system"], user, 0.7)
                        parsed = extract_json(text)
                        claims = claimed_pairs(parsed) if parsed else set()
                        n_viol = sum(1 for c in claims if c not in fact_set)
                        cand = {"parse_ok": parsed is not None,
                                "n_claimed": len(claims),
                                "n_violations": n_viol,
                                "n_in_fact": sum(1 for c in claims
                                                 if c in fact_set),
                                "raw_text": text}
                        cands.append(cand)
                        if cand["parse_ok"] and n_viol == 0:
                            chosen = cand  # 首个全合规候选即停
                            break
                    if chosen is None:
                        chosen = min(cands, key=lambda c: (c["n_violations"],
                                                           -c["n_claimed"]))
                    rec["rung3"] = {
                        "k_max": K_SAMPLES, "n_drawn": len(cands),
                        "fallback_used": chosen["n_violations"] > 0
                        or not chosen["parse_ok"],
                        "chosen": {k: v for k, v in chosen.items()
                                   if k != "raw_text"},
                        "gen_seconds_total": round(time.time() - t1, 1),
                        "chosen_text": chosen["raw_text"],
                        "cand_stats": [{k: v for k, v in c.items()
                                        if k != "raw_text"} for c in cands],
                    }

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1
            print(f"progress {n_done}/{len(test_rows)} "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)

    print("generation done; aggregating")
    aggregate()


def aggregate():
    """聚合：几何端点（清单内声称构造性为真；清单外声称需银标准核验——
    本函数只报 in-fact 口径，mask 核验由独立步骤补齐）。"""
    recs = [json.loads(l) for l in open(OUT)]
    from tools.stats_tests import wilson

    def agg_rungs(items, key):
        out = {}
        rows = [r for r in items if key in r]
        if not rows:
            return out
        if key == "rung1":
            get = lambda r: r["rung1"]
        else:
            get = lambda r: {**r["rung3"]["chosen"],
                             "parse_ok": r["rung3"]["chosen"]["parse_ok"]}
        parse_ok = [get(r)["parse_ok"] for r in rows]
        claimed = [get(r)["n_claimed"] for r in rows]
        infact = [get(r)["n_in_fact"] for r in rows]
        n_c, n_i = sum(claimed), sum(infact)
        # 事实覆盖率 = 被声称覆盖的事实对 / 引擎给出的事实对
        # （声称去重为无序对，每个清单内声称恰好覆盖一个事实对）
        n_fact = sum(r.get("n_touching_pairs") or 0 for r in rows)
        # 整层全合规 = 所有声称都在事实清单内（构造性为真）
        all_ok = [get(r)["parse_ok"] and get(r)["n_claimed"] > 0
                  and get(r)["n_claimed"] == get(r)["n_in_fact"]
                  for r in rows]
        out = {"n_layers": len(rows),
               "parse_rate": round(float(np.mean(parse_ok)), 4),
               "n_claimed": n_c,
               "adjacency_precision_micro_infact": round(n_i / n_c, 4)
               if n_c else None,
               "ci95": [round(x, 4) for x in wilson(n_i, n_c)] if n_c else None,
               "in_fact_list_rate": round(n_i / n_c, 4) if n_c else None,
               "fact_coverage": round(n_i / n_fact, 4) if n_fact else None,
               "n_fact_pairs": n_fact,
               "whole_layer_all_correct": round(float(np.mean(all_ok)), 4),
               "mean_claimed_per_layer": round(float(np.mean(claimed)), 2)}
        return out

    by_diff = defaultdict(list)
    for r in recs:
        by_diff[r["difficulty"]].append(r)
    summary = {
        "experiment": "C-2 基线链第 1/3 档：Qwen3-8B（bnb 4-bit）",
        "date": time.strftime("%Y-%m-%d"),
        "model": MODEL_ID, "k_samples": K_SAMPLES,
        "note": "adjacency 口径 = in-fact-list 成员判定（与银标准核验等价："
                "事实清单由银标准派生）；清单外声称的 mask 核验另补",
        "rung1_overall": agg_rungs(recs, "rung1"),
        "rung3_overall": agg_rungs(recs, "rung3"),
        "by_difficulty": {
            d: {"rung1": agg_rungs(rs, "rung1"), "rung3": agg_rungs(rs, "rung3")}
            for d, rs in sorted(by_diff.items())},
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "by_difficulty"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if "--aggregate-only" in __import__("sys").argv:
        # 支持 --tag xxx 指定聚合对象（默认基线）
        argv = __import__("sys").argv
        if "--tag" in argv:
            _tag = argv[argv.index("--tag") + 1]
        else:
            _tag = "baseline_qwen3-8b"
        OUT = Path(f"results/c2_llm_{_tag}.jsonl")
        SUMMARY = Path(f"results/c2_llm_{_tag}_summary.json")
        MODEL_ID = DEFAULT_MODEL
        aggregate()
    else:
        main()
