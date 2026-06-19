"""步骤3：将提取/翻译后的数据填入 role-play 模板。

读取 bin/ 下的英文和中文中间数据，取 id 交集实现 EN/ZH 对齐，
分别填入 Role_Play_PROMPT_EN 和 Role_Play_PROMPT_ZH 模板，
输出到 prompt/ 目录。

--max-dialogue-tokens 从头截断对话（去旧留新），控制 prompt token 数。
中英文统一使用 tokenizer 计数，不会因字符/token 比例不同而偏差。
"""

import argparse
import json
import os
import random
import re
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait as cf_wait
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from prompt_templates import Role_Play_PROMPT_EN, Role_Play_PROMPT_ZH

# 对话消息分隔（user: / assistant: 开头的一行）
_MSG_RE = re.compile(r'^(user: |assistant: )', re.MULTILINE)
# 只匹配 user: 用于计算轮数
_USER_RE = re.compile(r'^user: ', re.MULTILINE)

# 示例对话消息开头（cp 中的 Example Dialogue 段）
_CP_MSG_START = re.compile(
    r'^\{\{char\}\}(: |)|^\{\{user\}\}(: |)|^END_OF_DIALOG',
    re.MULTILINE,
)

# 轮数段分界
_BUCKETS = [(3, 5), (6, 10), (11, 20), (21, 50)]
_BUCKET_LAST = 51

# ---------- 路径 ----------
SCRIPT_DIR = Path(__file__).resolve().parent
BIN_DIR = SCRIPT_DIR / "bin"
PROMPT_DIR = SCRIPT_DIR / "prompt"

EN_INPUT = BIN_DIR / "pippa_deduped_extracted_en.jsonl"
ZH_INPUT = BIN_DIR / "pippa_deduped_extracted_zh.jsonl"
EN_OUTPUT = PROMPT_DIR / "prompt_en.jsonl"
ZH_OUTPUT = PROMPT_DIR / "prompt_zh.jsonl"


def _load_jsonl(path: Path) -> Optional[List[Dict[str, Any]]]:
    """加载 JSONL，返回条目列表；文件不存在返回 None。"""
    if not path.exists():
        print(f"[跳过] 文件不存在: {path}")
        return None
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            entries.append(json.loads(line))
    return entries


def _truncate_dialogue(text: str, max_tokens: int, tokenizer) -> Tuple[str, int, str]:
    """从头截断对话（去旧留新），返回 (截断后文本, round_count, round_bucket)。

    按 user: / assistant: 消息边界删除，不截断单条消息。
    max_tokens 基于 tokenizer 计数，中英文统一。
    """
    if max_tokens <= 0 or len(tokenizer.encode(text)) <= max_tokens:
        pass  # 不需要截断
    else:
        # 在消息边界切分（保留分隔符）
        parts = _MSG_RE.split(text)
        header = "" if _MSG_RE.match(text) else parts[0]
        msgs = parts[1:] if _MSG_RE.match(text) else parts[1:]
        msg_list = []
        for i in range(0, len(msgs) - 1, 2):
            sep = msgs[i]
            body = msgs[i + 1] if i + 1 < len(msgs) else ""
            msg_list.append(sep + body)

        # 从头部删除消息，直到 token 数 ≤ max_tokens
        header_tok = len(tokenizer.encode(header))
        while msg_list:
            total = header_tok + len(tokenizer.encode("".join(msg_list)))
            if total <= max_tokens:
                break
            msg_list.pop(0)

        text = header + "".join(msg_list) if msg_list else text

    # 计算截断后的轮数（只数 user: 消息数，与提取阶段一致）
    round_count = len(_USER_RE.findall(text))
    round_bucket = ""
    for lo, hi in _BUCKETS:
        if lo <= round_count <= hi:
            round_bucket = f"{lo}-{hi}"
            break
    if round_count >= _BUCKET_LAST:
        round_bucket = f"{_BUCKET_LAST}+"

    return text, round_count, round_bucket


def _truncate_cp(text: str, max_tokens: int, tokenizer) -> str:
    """截断 character_profile 中的示例对话（去旧留新），保留角色描述部分。
    按 {{char}} / {{user}} / END_OF_DIALOG 消息边界删除。
    """
    if max_tokens <= 0:
        return text
    if len(tokenizer.encode(text)) <= max_tokens:
        return text

    # 分离角色描述和示例对话
    ex_marker_en = "Example Dialogue:"
    ex_marker_zh = "示例对话："
    if ex_marker_zh in text:
        head, ex = text.split(ex_marker_zh, 1)
        ex = ex_marker_zh + ex
    elif ex_marker_en in text:
        head, ex = text.split(ex_marker_en, 1)
        ex = ex_marker_en + ex
    else:
        # 没有示例对话，截断整个文本（罕见）
        return text[:max_tokens * 2]  # rough fallback

    head_tok = len(tokenizer.encode(head))
    if head_tok >= max_tokens:
        # 角色描述本身就超长，保留头部
        return head[:max_tokens * 2] + ex[:100]

    # 将示例对话切成消息（在标记边界切分）
    msg_starts = [m.start() for m in _CP_MSG_START.finditer(ex)]
    if not msg_starts:
        return head + ex  # 没有消息边界，保持原样

    # 第一条消息之前的内容（"示例对话：\n" 等）
    ex_header = ex[:msg_starts[0]]
    msg_list = []
    for i, start in enumerate(msg_starts):
        end = msg_starts[i + 1] if i + 1 < len(msg_starts) else len(ex)
        msg_list.append(ex[start:end])

    # 从头部删除消息
    while msg_list:
        total_tok = head_tok + len(tokenizer.encode(ex_header + "".join(msg_list)))
        if total_tok <= max_tokens:
            break
        msg_list.pop(0)

    return head + ex_header + "".join(msg_list)


def _process_one(entry: dict, template: str, lang: str,
                  max_dialogue_tokens: int, max_cp_tokens: int,
                  tokenizer) -> Optional[dict]:
    """处理单条：截断 + 填模板。返回 out_entry 或 None。"""
    dialogue = entry["dialogue"]
    cp = entry["character_profile"]
    round_count = entry.get("round_count", 0)
    round_bucket = entry.get("round_bucket", "")
    was_truncated = False

    if tokenizer is not None:
        if max_dialogue_tokens > 0 and len(tokenizer.encode(dialogue)) > max_dialogue_tokens:
            old_rounds = round_count
            dialogue, round_count, round_bucket = _truncate_dialogue(
                dialogue, max_dialogue_tokens, tokenizer)
            was_truncated = True
        if max_cp_tokens > 0:
            cp = _truncate_cp(cp, max_cp_tokens, tokenizer)

    prompt = template.format(
        character_profile=cp,
        user_profile=entry["user_profile"],
        dialogue=dialogue,
    )
    return {
        "id": entry["id"],
        "bot_name": entry["bot_name"],
        "categories": entry.get("categories", []),
        "refer_category": entry.get("refer_category", ""),
        "round_count": round_count,
        "round_bucket": round_bucket,
        "lang": lang,
        "prompt": prompt,
        "completion": json.dumps(
            {"response": entry["completion"]}, ensure_ascii=False
        ),
        "_truncated": was_truncated,
        "_old_rounds": entry.get("round_count", 0),
    }


def build_prompts(
    entries: List[Dict[str, Any]],
    output_path: Path,
    template: str,
    lang: str,
    seed: int = 13,
    max_dialogue_tokens: int = 0,
    tokenizer=None,
    workers: int = 4,
) -> int:
    """将中间数据填入模板，写出最终 prompt JSONL。返回写入条数。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 断点续写：读取已完成 id
    done_ids = set()
    if output_path.exists():
        with open(output_path, encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    continue

    total_all = len(entries)
    pending = [e for e in entries if e["id"] not in done_ids]
    if not pending:
        print(f"[{lang}] 全部已完成 ({total_all} 条)，跳过。")
        return total_all

    # shuffle：打破采样顺序（同组聚集）— 只打乱待处理的
    rng = random.Random(seed)
    rng.shuffle(pending)

    total = len(pending)
    resumed = len(done_ids)
    mode = "a" if resumed else "w"
    if resumed:
        print(f"[{lang}] 断点续写: 已完成 {resumed}，待处理 {total}")

    truncated = 0
    count = 0
    _print_lock = threading.Lock()

    with open(output_path, mode, encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_process_one, e, template, lang,
                            max_dialogue_tokens, tokenizer): i
                for i, e in enumerate(pending)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                result = fut.result()
                if result is None:
                    continue
                was_truncated = result.pop("_truncated")
                old_rounds = result.pop("_old_rounds")
                count += 1
                if was_truncated:
                    truncated += 1

                with _print_lock:
                    progress = f"[{count}/{total}]"
                    tag = f" 截断: {old_rounds}→{result['round_count']}轮" \
                        if was_truncated else f" {result['round_count']}轮"
                    print(f"  [{lang}] {progress} {result['bot_name'][:20]}{tag}")

                out.write(json.dumps(result, ensure_ascii=False) + "\n")

    total_done = resumed + count
    if truncated:
        print(f"[{lang}] 本次 {count} 条，累计 {total_done}/{total_all}"
              f"（其中 {truncated} 条截断） → {output_path}")
    else:
        print(f"[{lang}] 本次 {count} 条，累计 {total_done}/{total_all}"
              f" → {output_path}")
    return total_done


def main() -> None:
    parser = argparse.ArgumentParser(description="将中间数据填入 role-play 模板")
    parser.add_argument("--en-input", type=str, default=str(EN_INPUT))
    parser.add_argument("--zh-input", type=str, default=str(ZH_INPUT))
    parser.add_argument("--en-output", type=str, default=str(EN_OUTPUT))
    parser.add_argument("--zh-output", type=str, default=str(ZH_OUTPUT))
    parser.add_argument("--en-only", action="store_true", help="只生成英文")
    parser.add_argument("--zh-only", action="store_true", help="只生成中文")
    parser.add_argument("--no-align", action="store_true",
                        help="跳过 EN/ZH 对齐（各自全量输出）")
    parser.add_argument("--max-dialogue-tokens", type=int, default=0,
                        help="dialogue 最大 token 数，从头截断去旧留新（0=不限）")
    parser.add_argument("--max-cp-tokens", type=int, default=0,
                        help="character_profile 示例对话最大 token 数（0=不限）")
    parser.add_argument("--model-path", type=str,
                        default="A:/Models/Qwen_Qwen2.5-7B-Instruct",
                        help="tokenizer 模型路径（用于精确 token 计数）")
    parser.add_argument("--workers", type=int, default=4,
                        help="并发线程数（默认 4）")
    parser.add_argument("--seed", type=int, default=13,
                        help="shuffle 随机种子（默认 13）")
    args = parser.parse_args()

    en_path = Path(args.en_input)
    zh_path = Path(args.zh_input)

    # 加载数据
    en_entries = None if args.zh_only else _load_jsonl(en_path)
    zh_entries = None if args.en_only else _load_jsonl(zh_path)

    # EN/ZH 对齐：取 id 交集
    if (not args.no_align and en_entries and zh_entries
            and len(en_entries) > 0 and len(zh_entries) > 0):
        en_ids = {e["id"] for e in en_entries}
        zh_ids = {e["id"] for e in zh_entries}
        common = en_ids & zh_ids
        en_only = en_ids - zh_ids
        zh_only = zh_ids - en_ids

        if en_only or zh_only:
            print(f"EN/ZH 对齐: 交集={len(common)} "
                  f"EN独有={len(en_only)} ZH独有={len(zh_only)}")
        else:
            print(f"EN/ZH 对齐: {len(common)} 条一致")

        en_entries = [e for e in en_entries if e["id"] in common]
        zh_entries = [e for e in zh_entries if e["id"] in common]

    # 加载 tokenizer（用于精确 token 计数截断）
    tokenizer = None
    if args.max_dialogue_tokens > 0:
        from transformers import AutoTokenizer
        print(f"加载 tokenizer: {args.model_path} ...")
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=True)

    # 确保输出目录存在
    Path(args.en_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.zh_output).parent.mkdir(parents=True, exist_ok=True)

    # 生成（EN/ZH 合并到一个线程池，共享进度）
    max_dt = args.max_dialogue_tokens
    max_cpt = args.max_cp_tokens
    workers = args.workers
    tasks = []
    if en_entries:
        tasks.append((en_entries, Path(args.en_output),
                      Role_Play_PROMPT_EN, "en"))
    if zh_entries:
        tasks.append((zh_entries, Path(args.zh_output),
                      Role_Play_PROMPT_ZH, "zh"))

    if not tasks:
        print("无数据，退出。")
        return

    # 合并所有待处理条目，标上语言和输出路径
    all_items = []
    for entries, out_path, tmpl, lang in tasks:
        # shuffle + 断点续写
        done_ids = set()
        if out_path.exists():
            with open(out_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except (json.JSONDecodeError, KeyError):
                        continue
        pending = [e for e in entries if e["id"] not in done_ids]
        rng = random.Random(args.seed)
        rng.shuffle(pending)
        if not pending:
            print(f"[{lang}] 全部已完成 ({len(entries)} 条)，跳过。")
            continue
        if done_ids:
            print(f"[{lang}] 断点续写: 已完成 {len(done_ids)}，待处理 {len(pending)}")
        for e in pending:
            all_items.append((e, tmpl, lang, str(out_path), len(done_ids)))

    if not all_items:
        print("所有语言已完成。")
        return

    # Ctrl+C 处理
    shutdown = threading.Event()
    def _on_shutdown(signum, frame):
        shutdown.set()
    signal.signal(signal.SIGINT, _on_shutdown)
    signal.signal(signal.SIGTERM, _on_shutdown)

    total = len(all_items)
    _print_lock = threading.Lock()
    _write_lock = threading.Lock()
    count = 0
    truncated = 0
    file_modes = {}

    def _process(item):
        if shutdown.is_set():
            return None
        entry, tmpl, lang, out_path_str = item[:4]
        return _process_one(entry, tmpl, lang, max_dt, max_cpt, tokenizer)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(_process, item): item for item in all_items}
        pending = set(futures.keys())
        while pending:
            if shutdown.is_set():
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                try:
                    ans = input("\n退出? (y/N): ").strip().lower()
                except EOFError:
                    ans = "y"
                finally:
                    signal.signal(signal.SIGINT, _on_shutdown)
                if ans == "y":
                    pool.shutdown(wait=False)
                    print(f"已中止，已完成 {count}/{total} 条（已写入磁盘）")
                    return
                else:
                    shutdown.clear()
                    print("继续运行...", flush=True)

            done, pending = cf_wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for fut in done:
                if shutdown.is_set():
                    break
                item = futures[fut]
                entry, tmpl, lang, out_path_str, resumed_count = item
                result = fut.result()
                if result is None:
                    continue
                was_truncated = result.pop("_truncated")
                old_rounds = result.pop("_old_rounds")

                with _write_lock:
                    out_path = Path(out_path_str)
                    if out_path_str not in file_modes:
                        file_modes[out_path_str] = "a" if resumed_count else "w"
                    with open(out_path, file_modes[out_path_str], encoding="utf-8") as out:
                        out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    file_modes[out_path_str] = "a"

                with _print_lock:
                    count += 1
                    if was_truncated:
                        truncated += 1
                    tag = f" 截断: {old_rounds}→{result['round_count']}轮" \
                        if was_truncated else f" {result['round_count']}轮"
                    print(f"  [{count}/{total}] [{lang}] {result['bot_name'][:20]}{tag}")
    except KeyboardInterrupt:
        shutdown.set()
    finally:
        pool.shutdown(wait=False)

    if truncated:
        print(f"完成: {count} 条（其中 {truncated} 条截断）")
    else:
        print(f"完成: {count} 条")
    print("完成。")


if __name__ == "__main__":
    main()
