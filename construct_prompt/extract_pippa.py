"""步骤1：从 PIPPA 数据集提取 role-play 所需字段。

从每条对话中提取所有合格的 assistant 回复位置，生成多条训练样本。
支持 --per-cat-round 按（类别, 轮数段）双层均衡采样，
支持 --max-dialogue-chars 控制上下文最大长度（从尾部截断，保留头部）。

输出中间格式: {id, bot_name, categories, refer_category, round_count,
              round_bucket, character_profile, user_profile, dialogue, completion}
"""

import argparse
import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

# ---------- 路径 ----------
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR.parent / "row_data" / "pippa_deduped.jsonl"
DEFAULT_OUTPUT = SCRIPT_DIR / "bin" / "pippa_deduped_extracted_en.jsonl"

# ---------- 轮数段定义 ----------
ROUND_BUCKETS = [
    (3, 5, "3-5"),
    (6, 10, "6-10"),
    (11, 20, "11-20"),
    (21, 50, "21-50"),
    (51, float("inf"), "51+"),
]


# ============================================================
# 工具函数
# ============================================================

def _stars_to_parens(text: str) -> str:
    """将 *action* 转换为 (action)，跳过 **bold** 等双星号格式。"""
    return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"(\1)", text)


def bucket_round(n: int) -> str:
    """将 user 消息数映射到轮数段标签。"""
    for lo, hi, label in ROUND_BUCKETS:
        if lo <= n <= hi:
            return label
    return "51+"


# ============================================================
# 核心提取逻辑
# ============================================================

def build_character_profile(entry: Dict[str, Any]) -> str:
    """构造 character_profile（原始文本，不做 * → () 转换）。"""
    desc = (entry.get("bot_description") or "").strip()
    defs = (entry.get("bot_definitions") or "").strip()

    parts: List[str] = []
    if desc:
        parts.append(f"Character Description:\n{desc}")
    if defs:
        parts.append(f"Example Dialogue:\n{defs}")

    if not parts:
        return "无"
    return "\n\n".join(parts)


# 最少 user 消息数（轮数段最小值，硬编码）
_MIN_USER_DIALOGUE = 3


def check_entry_quality(entry: Dict[str, Any]) -> bool:
    """纯结构检查，判断条目是否至少能产出一个合格样本。

    检查：
    1. 有角色信息
    2. conversation 非空
    3. 至少存在一个 assistant 位置：前驱是 user 且前面 ≥ 3 条 user
    """
    desc = (entry.get("bot_description") or "").strip()
    defs = (entry.get("bot_definitions") or "").strip()
    if not desc and not defs:
        return False

    conversation = entry.get("conversation", [])
    if not conversation:
        return False

    user_count = 0
    for i, msg in enumerate(conversation):
        if msg.get("is_human", True):
            user_count += 1
            continue
        if i > 0 and conversation[i - 1].get("is_human", True) \
                and user_count >= _MIN_USER_DIALOGUE:
            return True

    return False


def truncate_conversation(conversation: List[Dict[str, Any]],
                           max_chars: int) -> List[Dict[str, Any]]:
    """从尾部删除消息，保留头部，使总估算字符数 ≤ max_chars。"""
    if max_chars <= 0:
        return conversation
    # 预计算每条消息的估算字符数
    lens = [len(m.get("message", "")) + 12 for m in conversation]
    total = sum(lens)
    if total <= max_chars:
        return conversation
    # 从尾部逐条删除
    for cut in range(len(conversation) - 1, -1, -1):
        total -= lens[cut]
        if total <= max_chars:
            return conversation[:cut]
    return []  # 极端情况：全删


def extract_samples(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """从对话中提取所有合格样本，只返回索引元数据（不含文本）。

    每个样本对应一个 assistant 回复位置，满足：
    - 前驱消息是 user
    - 前面至少有 3 条 user 消息

    截断由调用方在传入前完成，本函数不处理。
    返回列表元素为 {assistant_idx, round_count, round_bucket}。
    """
    conversation = entry.get("conversation", [])
    samples: List[Dict[str, Any]] = []

    user_count = 0
    for i, msg in enumerate(conversation):
        if msg.get("is_human", True):
            user_count += 1
            continue

        # assistant 位置：前驱必须是 user
        if i == 0 or not conversation[i - 1].get("is_human", True):
            continue
        if user_count < _MIN_USER_DIALOGUE:
            continue

        samples.append({
            "assistant_idx": i,
            "round_count": user_count,
            "round_bucket": bucket_round(user_count),
        })

    return samples


def build_sample_text(entry: Dict[str, Any], assistant_idx: int) -> "tuple[str, str]":
    """根据原始条目构建 (dialogue_context, completion) 文本。

    截断由调用方在传入前完成，此处直接用 conversation[:assistant_idx]。
    不做 * → () 转换。
    """
    conversation = entry.get("conversation", [])

    lines: List[str] = []
    for m in conversation[:assistant_idx]:
        role = "user" if m.get("is_human", True) else "assistant"
        lines.append(f"{role}: {m.get('message', '')}")

    completion = conversation[assistant_idx].get("message", "")
    return ("\n".join(lines), completion)


# ============================================================
# 采样逻辑
# ============================================================

def sample_by_cat_round(
    samples: List[Dict[str, Any]],
    per_cat_round: int,
    max_per_char: int,
    max_per_entry: int,
    seed: int,
) -> "tuple[List[int], Dict[int, str], List[dict]]":
    """按（类别, 轮数段）双层均衡采样。

    max_per_entry 限制每个原始对话最多被选中几条样本，防止长对话主导采样。
    返回 (selected_indices, refer_category_map, pool_seq)。
    """
    rng = random.Random(seed)

    # 按 (cat, bucket) 分组
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for si, s in enumerate(samples):
        cats = s.get("_categories") or ["__no_cat__"]
        bucket = s["round_bucket"]
        for c in cats:
            groups[(str(c), bucket)].append(si)

    # 加权争议度：Σ(1/pool_size)，低争议（专属/大池）优先选
    contention: Dict[int, float] = {}
    for idx_list in groups.values():
        w = 1.0 / len(idx_list)
        for si in idx_list:
            contention[si] = contention.get(si, 0.0) + w

    # 加权随机排列（不放回）：log(U)/weight 排序，专属样本大概率靠前但非绝对
    for key, idx_list in groups.items():
        scored = []
        for si in idx_list:
            w = 1.0 / max(contention[si], 0.001)
            # weighted random permutation: P(排在前面) ∝ weight
            score = math.log(rng.random()) / w
            scored.append((score, si))
        scored.sort(key=lambda x: x[0])
        groups[key] = [si for _, si in scored]

    selected: Set[int] = set()
    refer_cat: Dict[int, str] = {}  # sample_index → 被选中的类别
    char_counts: Dict[str, int] = {}
    entry_counts: Dict[int, int] = {}  # entry_idx → 已选中数

    def _can_pick(si: int) -> bool:
        if si in selected:
            return False
        name = samples[si].get("bot_name", "Unknown")
        if char_counts.get(name, 0) >= max_per_char:
            return False
        eidx = samples[si].get("entry_idx", -1)
        if max_per_entry > 0 and entry_counts.get(eidx, 0) >= max_per_entry:
            return False
        return True

    # 候选池小的优先选，避免被大类抢光
    seq: List[dict] = []  # 采样顺序记录
    for (cat, _bucket), idx_list in sorted(groups.items(),
                                             key=lambda x: len(x[1])):
        pool_size = len(idx_list)
        picked = 0
        for si in idx_list:
            if picked >= per_cat_round:
                break
            if _can_pick(si):
                selected.add(si)
                refer_cat[si] = cat
                name = samples[si].get("bot_name", "Unknown")
                char_counts[name] = char_counts.get(name, 0) + 1
                eidx = samples[si].get("entry_idx", -1)
                entry_counts[eidx] = entry_counts.get(eidx, 0) + 1
                picked += 1
        seq.append({
            "cat": cat, "bucket": _bucket,
            "pool": pool_size, "picked": picked,
        })

    return sorted(selected), refer_cat, seq


# ============================================================
# 主入口
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="从 PIPPA 提取 role-play 字段")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT),
                        help="输入 JSONL 路径")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                        help="输出 JSONL 路径")
    parser.add_argument("--sample", type=int, default=0,
                        help="只读取前 N 条原始条目（0=全部）")
    parser.add_argument("--per-cat-round", type=int, default=0,
                        help="每个（类别, 轮数段）采样 N 条（0=全量输出）")
    parser.add_argument("--max-dialogue-chars", type=int, default=0,
                        help="dialogue 最大字符数，从尾截断保留头部（0=不限）")
    parser.add_argument("--max-per-char", type=int, default=5,
                        help="采样时每角色上限（默认 5）")
    parser.add_argument("--max-per-entry", type=int, default=3,
                        help="采样时每对话上限（默认 3，0=不限）")
    parser.add_argument("--seed", type=int, default=13,
                        help="随机种子（默认 13）")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"[错误] 输入文件不存在: {input_path}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # 步骤1：读取原始数据
    # ================================================================
    raw_entries: List[Dict[str, Any]] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            raw_entries.append(json.loads(line))

    total_raw = len(raw_entries)
    if args.sample > 0:
        raw_entries = raw_entries[: args.sample]
        print(f"--sample {args.sample}: 截取前 {len(raw_entries)} 条")
    else:
        print(f"读取 {total_raw} 条")

    # ================================================================
    # 步骤2：对话截断
    # ================================================================
    max_chars = args.max_dialogue_chars
    entries: List[Dict[str, Any]] = []  # 截断后的条目副本
    for entry in raw_entries:
        conv = entry.get("conversation", [])
        if max_chars > 0:
            conv = truncate_conversation(conv, max_chars)
        truncated = dict(entry)
        truncated["conversation"] = conv
        entries.append(truncated)

    # ================================================================
    # 步骤3：质量过滤 + 多样本提取
    # ================================================================
    all_samples: List[Dict[str, Any]] = []
    qualified = 0
    skipped = 0

    for i, entry in enumerate(entries):
        if not check_entry_quality(entry):
            skipped += 1
            continue
        qualified += 1

        bot = entry.get("bot_name", "Unknown")
        cats = entry.get("categories") or ["__no_cat__"]

        for s in extract_samples(entry):
            s["entry_idx"] = i
            s["bot_name"] = bot
            s["_categories"] = cats
            all_samples.append(s)

    print(f"质量过滤: {qualified} 通过 / {len(entries)} 输入" +
          (f"（跳过 {skipped} 条）" if skipped else ""))
    print(f"多样本提取: {len(all_samples)} 条样本（来自 {qualified} 个对话）")

    if not all_samples:
        print("[错误] 没有提取到任何样本")
        sys.exit(1)

    # ================================================================
    # 步骤4：轮数分层采样
    # ================================================================
    if args.per_cat_round > 0:
        pcr = args.per_cat_round
        n_buckets = len(ROUND_BUCKETS)
        n_cats = len(set(
            c for s in all_samples
            for c in (s["_categories"] or ["__no_cat__"])
        ))
        est = n_cats * n_buckets * pcr
        print(f"轮数分层采样: {pcr} 条/（类别×轮数段），类别={n_cats}，"
              f"轮数段={n_buckets}，上限 {est} 条")

        selected, refer_cat_map, pool_seq = sample_by_cat_round(
            all_samples, pcr, args.max_per_char, args.max_per_entry, args.seed)
        for si in selected:
            all_samples[si]["refer_category"] = refer_cat_map.get(si, "")
        all_samples = [all_samples[i] for i in selected]

        # 写采样顺序
        seq_path = output_path.parent / "extract_seq.csv"
        with open(seq_path, "w", encoding="utf-8", newline="") as sf:
            w = csv.writer(sf)
            w.writerow(["order", "cat", "bucket", "pool_size", "picked"])
            for i, s in enumerate(pool_seq):
                w.writerow([i, s["cat"], s["bucket"], s["pool"], s["picked"]])
        print(f"采样顺序 → {seq_path}")

        # 统计实际分布
        dist: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for s in all_samples:
            for c in (s["_categories"] or ["__no_cat__"]):
                dist[str(c)][s["round_bucket"]] += 1
        for cat in sorted(dist):
            buckets = ", ".join(f"{b}={dist[cat][b]}" for b in
                                ["3-5", "6-10", "11-20", "21-50", "51+"])
            print(f"  {cat}: {buckets}")
        print(f"  (共 {len(dist)} 个类别)")

    # ================================================================
    # 步骤5：* → () 转换 + 写入（按需构建文本）
    # ================================================================
    with open(output_path, "w", encoding="utf-8") as out:
        for i, s in enumerate(all_samples):
            entry = entries[s["entry_idx"]]
            dialogue, completion = build_sample_text(
                entry, s["assistant_idx"])
            out_entry = {
                "id": i,
                "bot_name": s["bot_name"],
                "categories": s.get("_categories", []),
                "refer_category": s.get("refer_category", ""),
                "round_count": s["round_count"],
                "round_bucket": s["round_bucket"],
                "character_profile":
                    _stars_to_parens(build_character_profile(entry)),
                "user_profile": "无",
                "dialogue": _stars_to_parens(dialogue),
                "completion": _stars_to_parens(completion),
            }
            out.write(json.dumps(out_entry, ensure_ascii=False) + "\n")
            if (i + 1) % 5000 == 0:
                print(f"  已写入 {i + 1} 条...", flush=True)

    print(f"完成 → {output_path} （{len(all_samples)} 条）")


if __name__ == "__main__":
    main()
