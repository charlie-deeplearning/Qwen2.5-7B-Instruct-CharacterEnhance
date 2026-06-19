"""步骤2：将提取后的英文数据翻译为中文。

读取 bin/pippa_deduped_extracted_en.jsonl，
调用 OpenAI 兼容接口翻译 character_profile、dialogue、completion 三个字段。

翻译策略（四级降级）：
 1. 主 API 拼接：<SEG> 拼接 + 重试 RETRY_COUNT 次
    └─ 全部失败 → 降级
 2. 备用 API 拼接：同上（先穷尽所有拼接可能）
    └─ 失败 → 降级
 3. 主 API 逐段：顺序调用，无嵌套线程池
    └─ 失败 → 降级
 4. 备用 API 逐段

标记不过模型，翻译后原样拼回。标记 100% 不丢失。
条目级并发：ThreadPoolExecutor(CONCURRENCY + CONCURRENCY_FALLBACK)，
主/备 API 各自 BoundedSemaphore 控制同时在飞请求数。
断点续传：独立写入线程，每翻译一条立即写入磁盘。
"""

import argparse
import datetime
import json
import os
import re
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait as cf_wait
from pathlib import Path
from queue import Queue
from typing import Any, Dict, List, Optional

# Windows Git Bash 终端编码修复
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ---------- 路径 ----------
SCRIPT_DIR = Path(__file__).resolve().parent

# ---------- 翻译配置 ----------
_ENV_FILE = SCRIPT_DIR / ".env.translate"
_DEFAULTS = {
    "BASE_URL": "http://localhost:8000/v1",
    "API_KEY": "not-needed",
    "MODEL": "qwen2.5-7b-instruct",
    "BASE_URL_FALLBACK": "",
    "API_KEY_FALLBACK": "",
    "MODEL_FALLBACK": "",
    "CONCURRENCY": "1",
    "CONCURRENCY_FALLBACK": "1",
    "RETRY_COUNT": "2",
}
_ENV = dict(_DEFAULTS)
if _ENV_FILE.exists():
    with open(_ENV_FILE, encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _key, _, _val = _line.partition("=")
            _key = _key.strip()
            _val = _val.strip()
            if _key in _ENV:
                _ENV[_key] = _val

BASE_URL = _ENV["BASE_URL"]
API_KEY = _ENV["API_KEY"]
MODEL = _ENV["MODEL"]
BASE_URL_FB = _ENV.get("BASE_URL_FALLBACK", "")
API_KEY_FB = _ENV.get("API_KEY_FALLBACK", "")
MODEL_FB = _ENV.get("MODEL_FALLBACK", "")
HAS_FALLBACK = bool(BASE_URL_FB and MODEL_FB)
CONCURRENCY = int(_ENV.get("CONCURRENCY", "4"))
CONCURRENCY_FALLBACK = int(_ENV.get("CONCURRENCY_FALLBACK", "2"))
RETRY_COUNT = int(_ENV.get("RETRY_COUNT", "2"))
DEFAULT_INPUT = SCRIPT_DIR / "bin" / "pippa_deduped_extracted_en.jsonl"
DEFAULT_OUTPUT = SCRIPT_DIR / "bin" / "pippa_deduped_extracted_zh.jsonl"

# 全局并发控制（跨条目共享）
_main_sem: Optional[threading.BoundedSemaphore] = None
_fb_sem: Optional[threading.BoundedSemaphore] = None

# 全局关闭标志
_shutdown_requested = threading.Event()

_SEG_DELIM = "<SEG>"  # 分段拼接分隔符，模型必须原样保留

# 三个翻译字段
_FIELDS = ["cp", "dial", "comp"]

# ---------- 标记正则 ----------
_MARKER_RE = re.compile(
    r'(^\{\{char\}\}: |^\{\{user\}\}: |'
    r'\{\{char\}\}|\{\{user\}\}|'
    r'END_OF_DIALOG|'
    r'^user: |^assistant: )',
    re.MULTILINE,
)

# ---------- 翻译提示 ----------
TRANSLATE_SYSTEM = """你是一个专业的英文到中文翻译助手，专门翻译角色扮演对话数据。请严格按照以下规则翻译：

1. 翻译为自然流畅的中文口语，保留角色语气和情感
2. 英文动作表情 (...) 转为中文动作表情 （...），例如 (laugh) → （笑）
3. 不要添加任何解释或注释，只输出翻译结果
4. 保留原文的换行和空行结构
5. 将 "Character Description:" 翻译为 "角色描述："，"Example Dialogue:" 翻译为 "示例对话："
6. 文本中的 <SEG> 是分隔符，必须原样保留，不要翻译或修改"""

TRANSLATE_USER_SEGMENT = "将以下英文翻译为中文，保留所有 <SEG> 分隔符：\n\n{text}"

# 逐段模式用 —— 不提示 <SEG>，避免模型在无分隔符的文本中主动生成
TRANSLATE_USER_SIMPLE = "将以下英文翻译为中文：\n\n{text}"


# ============================================================
# 分段逻辑
# ============================================================

def split_by_markers(text: str) -> List[Dict[str, str]]:
    """在标记边界切开文本，返回 [{type, text}]。"""
    parts = _MARKER_RE.split(text)
    segments: List[Dict[str, str]] = []
    for part in parts:
        if part is None or part == "":
            continue
        if _MARKER_RE.fullmatch(part):
            segments.append({"type": "marker", "text": part})
        else:
            segments.append({"type": "text", "text": part})
    return segments


# ============================================================
# 翻译核心
# ============================================================

def _init_client(base_url: str, api_key: str):
    import httpx
    from openai import OpenAI
    http = httpx.Client(proxy=None, timeout=httpx.Timeout(600, connect=10))
    return OpenAI(base_url=base_url, api_key=api_key, http_client=http)


def _ws_frame(text: str) -> "tuple[str, str, str]":
    """提取首尾空白，返回 (prefix, body, suffix)。"""
    b = text.strip()
    if not b:
        return (text, "", "")
    prefix = text[: len(text) - len(text.lstrip())]
    suffix = text[len(text.rstrip()):]
    return (prefix, b, suffix)


def _call_api(client, body: str, model: str, sem: Optional[threading.BoundedSemaphore],
              max_tok: Optional[int] = None, tag: str = "",
              user_prompt: str = TRANSLATE_USER_SEGMENT) -> Optional[dict]:
    """单次 API 调用。sem 用于并发控制，None 表示不限。max_tok=None 表示不设上限。"""
    if _shutdown_requested.is_set():
        return None
    if sem:
        sem.acquire()
    try:
        kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": TRANSLATE_SYSTEM},
                {"role": "user", "content": user_prompt.replace("{text}", body)},
            ],
            "temperature": 0.3,
        }
        if max_tok is not None:
            kwargs["max_tokens"] = max_tok
        resp = client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content
        usage = getattr(resp, "usage", None)
        if not content or not content.strip():
            return None
        tok = None
        if usage:
            p, c = usage.prompt_tokens, usage.completion_tokens
            tok = {"prompt": p, "completion": c, "total": p + c}
        return {"content": content.strip(), "tokens": tok}
    except Exception as e:
        prefix = f"  [{tag}] " if tag else "  "
        print(f"{prefix}✗ {type(e).__name__}: {str(e)[:120]}", flush=True)
        return None
    finally:
        if sem:
            sem.release()


def _reassemble(segments: List[Dict[str, str]],
                translated_bodies: List[str],
                framed: List[tuple]) -> str:
    """用翻译结果拼回完整文本。"""
    body_iter = iter(translated_bodies)
    result_parts = []
    frame_idx = 0
    for seg in segments:
        if seg["type"] == "marker":
            result_parts.append(seg["text"])
        elif not seg["text"].strip():
            result_parts.append(seg["text"])
        else:
            _, prefix, _, suffix = framed[frame_idx]
            result_parts.append(prefix + next(body_iter) + suffix)
            frame_idx += 1
    return "".join(result_parts)


def _framed_bodies(text: str, fname: str,
                   all_framed: list, all_field_segs: dict):
    """提取一个字段的 framed text bodies，追加到全局列表。"""
    segs = split_by_markers(text)
    all_field_segs[fname] = segs
    for i, seg in enumerate(segs):
        if seg["type"] == "marker" or not seg["text"].strip():
            continue
        prefix, body, suffix = _ws_frame(seg["text"])
        if body:
            all_framed.append((fname, i, prefix, body, suffix))


def _distribute(translated_bodies: list, all_framed: list,
                all_field_segs: dict) -> dict:
    """将翻译结果按字段分发并拼回。返回 {fname: assembled_text}。"""
    outputs = {}
    offset = 0
    for fname in _FIELDS:
        segs = all_field_segs[fname]
        n = sum(1 for f in all_framed if f[0] == fname)
        field_bodies = translated_bodies[offset:offset + n]
        field_framed = [f[1:] for f in all_framed if f[0] == fname]
        outputs[fname] = _reassemble(segs, field_bodies, field_framed)
        offset += n
    return outputs


def _try_joined(client, joined: str, model: str,
                 sem: Optional[threading.BoundedSemaphore],
                 n_total: int, eid: int, name: str, label: str, t0: float) \
        -> "tuple[Optional[list], Optional[dict]]":
    """拼接翻译 + SEG 丢失重试。返回 (translated_bodies, tokens) 或 (None, None)。"""
    for attempt in range(1, RETRY_COUNT + 2):
        result = _call_api(client, joined, model, sem, tag=f"{eid} {name}")
        if result is not None:
            bodies = result["content"].split(_SEG_DELIM)
            if len(bodies) == n_total:
                # 防止模型在译文 body 中夹带 <SEG>（虽然 count 碰巧对了）
                if any(_SEG_DELIM in b for b in bodies):
                    elapsed = time.time() - t0
                    print(f"  [{eid}] {name} {label}SEG残留 重试 {attempt}/{RETRY_COUNT+1} ({elapsed:.0f}s)", flush=True)
                    continue
                return bodies, result["tokens"]
            elapsed = time.time() - t0
            print(f"  [{eid}] {name} {label}SEG丢失 重试 {attempt}/{RETRY_COUNT+1} ({elapsed:.0f}s)", flush=True)
            continue
        else:
            print(f"  [{eid}] {name} {label}API调用失败 ({time.time()-t0:.0f}s)", flush=True)
            break
    return None, None


def _segment_sequential(client, framed: list, model: str,
                        sem: Optional[threading.BoundedSemaphore],
                        tag: str = "", t0: float = 0,
                        eid: int = 0, name: str = "") \
        -> "tuple[Optional[list], Optional[dict]]":
    """逐段顺序翻译（无嵌套线程池）。
    返回 (translated_bodies, tok_info) 或 (None, None)。
    """
    results: List[str] = []
    prompt_t = 0
    comp_t = 0
    n = len(framed)

    for i, item in enumerate(framed):
        if _shutdown_requested.is_set():
            return None, None
        _, _, prefix, body, suffix = item
        r = _call_api(client, body, model, sem, tag=tag,
                      user_prompt=TRANSLATE_USER_SIMPLE)
        if r is None:
            print(f"\r  [{eid}] {name} 逐段 {i+1}/{n} API失败 ({time.time()-t0:.0f}s)",
                  flush=True)
            return None, None
        # 检查模型是否在逐段翻译中幻觉出 <SEG>
        if _SEG_DELIM in r["content"]:
            print(f"\r  [{eid}] {name} 逐段 {i+1}/{n} 幻觉<SEG> ({time.time()-t0:.0f}s)",
                  flush=True)
            return None, None
        results.append(prefix + r["content"] + suffix)
        if r["tokens"]:
            prompt_t += r["tokens"]["prompt"]
            comp_t += r["tokens"]["completion"]
        print(f"\r  [{eid}] {name} 逐段 {i+1}/{n} ({time.time()-t0:.0f}s)",
              end="", flush=True)

    print(f"\r  [{eid}] {name} 逐段 {n}/{n} 完成 ({time.time()-t0:.0f}s)" + " " * 10)
    tok_info = {"prompt": prompt_t, "completion": comp_t, "total": prompt_t + comp_t} \
        if prompt_t > 0 else None
    return results, tok_info


def _translate_entry(
    client, cp_text: str, dial_text: str, comp_text: str, model: str,
    client_fb=None, model_fb: str = "", t0: float = 0,
    eid: int = 0, name: str = "",
) -> "tuple[Optional[str], Optional[str], Optional[str], Optional[dict], int]":
    """翻译一条完整条目。返回 (cp, dial, comp, tokens, path)。

    path: 0=无text body  1=主拼接  2=备用拼接  3=主逐段  4=备用逐段
    """
    all_framed: list = []
    all_field_segs: dict = {}
    for fname, text in zip(_FIELDS, [cp_text, dial_text, comp_text]):
        _framed_bodies(text, fname, all_framed, all_field_segs)

    n_total = len(all_framed)
    if n_total == 0:
        return cp_text, dial_text, comp_text, None, 0

    bodies = [f[3] for f in all_framed]
    if not bodies:
        return cp_text, dial_text, comp_text, None, 0
    joined = _SEG_DELIM.join(bodies)

    def _distribute_and_return(bodies_list, tokens, path):
        out = _distribute(bodies_list, all_framed, all_field_segs)
        return out["cp"], out["dial"], out["comp"], tokens, path

    # === ① 主 API 拼接 ===
    bodies2, tok = _try_joined(client, joined, model, _main_sem,
                               n_total, eid, name, "主", t0)
    if bodies2:
        return _distribute_and_return(bodies2, tok, 1)

    # === ② 备用 API 拼接 ===
    if client_fb:
        print(f"  [{eid}] {name} 切换备用拼接 ({time.time()-t0:.0f}s)", flush=True)
        bodies2, tok = _try_joined(client_fb, joined, model_fb, _fb_sem,
                                   n_total, eid, name, "备用 ", t0)
        if bodies2:
            return _distribute_and_return(bodies2, tok, 2)

    # === ③ 主 API 逐段 ===
    print(f"  [{eid}] {name} 降级主逐段 {n_total}段 ({time.time()-t0:.0f}s)", flush=True)
    bodies2, tok = _segment_sequential(client, all_framed, model, _main_sem,
                                       tag=f"{eid} {name}", t0=t0, eid=eid, name=name)
    if bodies2 is not None:
        return _distribute_and_return(bodies2, tok, 3)

    # === ④ 备用 API 逐段 ===
    if client_fb:
        print(f"  [{eid}] {name} 降级备用逐段 {n_total}段 ({time.time()-t0:.0f}s)", flush=True)
        bodies2, tok = _segment_sequential(client_fb, all_framed, model_fb, _fb_sem,
                                           tag=f"{eid} {name}", t0=t0, eid=eid, name=name)
        if bodies2 is not None:
            return _distribute_and_return(bodies2, tok, 4)

    return None, None, None, None, 0


# ============================================================
# 辅助函数
# ============================================================

def load_done_ids(path: Path) -> "set[int]":
    ids = set()
    if not path.exists():
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return ids


def _seg_count(text: str) -> int:
    return sum(1 for s in split_by_markers(text)
               if s["type"] == "text" and s["text"].strip())


# ============================================================
# 写入线程
# ============================================================

class _WriteWorker:
    """独立写入线程：从队列取结果写入文件，避免主线程 I/O 阻塞。"""

    def __init__(self, path: str, mode: str):
        self._queue: Queue = Queue()
        self._path = path
        self._mode = mode
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._written = 0
        self._errors = 0

    def start(self):
        self._thread.start()

    def put(self, entry: dict):
        self._queue.put(entry)

    def stop(self):
        """发送停止信号并等待写入线程结束。"""
        self._queue.put(None)  # 毒丸
        self._thread.join(timeout=30)

    @property
    def count(self) -> int:
        return self._written

    @property
    def error_count(self) -> int:
        return self._errors

    def _run(self):
        try:
            with open(self._path, self._mode, encoding="utf-8") as out:
                while True:
                    entry = self._queue.get()
                    if entry is None:
                        break
                    try:
                        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        out.flush()
                        self._written += 1
                    except Exception as e:
                        self._errors += 1
                        eid = entry.get("id", "?")
                        print(f"\n  [写入失败] id={eid}: {e}", file=sys.stderr)
        except Exception as e:
            print(f"\n  [写入线程致命错误] {e}", file=sys.stderr)


# ============================================================
# 信号处理
# ============================================================

def _on_shutdown(signum, frame):
    """Ctrl+C 请求退出。"""
    _shutdown_requested.set()


# ============================================================
# 主入口
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="翻译提取后的 PIPPA 数据")
    parser.add_argument("--sample", type=int, default=0, help="只翻译前 N 条（0=全部）")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT), help="输入 JSONL")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="输出 JSONL")
    args = parser.parse_args()

    # 注册信号处理
    signal.signal(signal.SIGINT, _on_shutdown)
    signal.signal(signal.SIGTERM, _on_shutdown)

    input_path = Path(args.input)
    output_path = Path(args.output)
    log_path = output_path.parent / "translate.log"

    if not input_path.exists():
        print(f"[错误] 输入文件不存在: {input_path}，请先运行 extract.sh")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_entries: List[Dict[str, Any]] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            all_entries.append(json.loads(line))

    total = len(all_entries)
    if args.sample > 0:
        all_entries = all_entries[: args.sample]

    done_ids = load_done_ids(output_path)
    if done_ids:
        print(f"断点续传: 已完成 {len(done_ids)} 条")
    pending = [e for e in all_entries if e["id"] not in done_ids]

    if not pending:
        print("所有条目已完成。")
        return

    # 初始化
    client = _init_client(BASE_URL, API_KEY)
    pool_size = CONCURRENCY + CONCURRENCY_FALLBACK
    print(f"主 API: {BASE_URL} / {MODEL}  (最大并发={CONCURRENCY})")
    if HAS_FALLBACK:
        client_fb = _init_client(BASE_URL_FB, API_KEY_FB)
        print(f"备用 API: {BASE_URL_FB} / {MODEL_FB}  (最大并发={CONCURRENCY_FALLBACK})")
    else:
        client_fb = None
    print(f"本地线程池={pool_size}，共 {len(pending)} 条待翻译（总计 {total}）")
    print(f"日志 → {log_path}")
    print(f"输出 → {output_path}")
    print()

    # 全局并发信号量
    global _main_sem, _fb_sem
    _main_sem = threading.BoundedSemaphore(CONCURRENCY)
    _fb_sem = threading.BoundedSemaphore(CONCURRENCY_FALLBACK) if HAS_FALLBACK else None

    # 日志
    log_fh = open(log_path, "a", encoding="utf-8")
    _log_lock = threading.Lock()

    def _log(eid: int, bot: str, status: str, elapsed: float,
             tokens: Optional[dict] = None, model: str = "",
             path: int = 0, error: str = "",
             fields: Optional[dict] = None) -> None:
        entry = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "id": eid, "bot_name": bot, "status": status,
            "elapsed": round(elapsed, 1),
            "tok_s": round(tokens["total"] / elapsed, 1) if tokens and elapsed > 0 else 0,
            "tokens": tokens or {},
            "model": model or MODEL,
            "path": path,
            "via_fallback": path >= 3,
            "error": error,
        }
        if fields:
            entry["fields"] = fields
        with _log_lock:
            log_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            log_fh.flush()

    # 线程安全计数器
    _cnt_lock = threading.Lock()
    written = 0
    failed = 0
    via_fallback = 0
    t_start = time.time()

    def _process_one(entry: dict) -> Optional[dict]:
        """处理单条：翻译 → 返回 out_entry 或 None。"""
        nonlocal written, failed, via_fallback

        bot_name = entry.get("bot_name", "Unknown")[:25]
        eid = entry["id"]

        t0 = time.time()
        cp_en = entry.get("character_profile", "")
        dial_en = entry.get("dialogue", "")
        comp_en = entry.get("completion", "")

        seg_total = _seg_count(cp_en) + _seg_count(dial_en) + _seg_count(comp_en)
        if not _shutdown_requested.is_set():
            print(f"  [{eid}] {bot_name} 翻译中 seg={seg_total}...", flush=True)

        cp_zh, dial_zh, comp_zh, agg_tok, path = _translate_entry(
            client, cp_en, dial_en, comp_en, MODEL,
            client_fb, MODEL_FB if HAS_FALLBACK else "", t0=t0, eid=eid, name=bot_name)
        elapsed = time.time() - t0

        seg_cp = _seg_count(cp_en)
        seg_dial = _seg_count(dial_en)
        seg_comp = _seg_count(comp_en)
        fields = {
            "cp":  {"in": len(cp_en),  "out": len(cp_zh) if cp_zh else 0, "seg": seg_cp},
            "dial": {"in": len(dial_en), "out": len(dial_zh) if dial_zh else 0, "seg": seg_dial},
            "comp": {"in": len(comp_en), "out": len(comp_zh) if comp_zh else 0, "seg": seg_comp},
        }

        if cp_zh is None or dial_zh is None or comp_zh is None:
            with _cnt_lock:
                failed += 1
                current = len(done_ids) + written + failed
            if _shutdown_requested.is_set():
                return None
            bad = [k for k, v in {"cp": cp_zh, "dial": dial_zh, "comp": comp_zh}.items() if v is None]
            _log(eid, bot_name, "api_err", elapsed, agg_tok, MODEL,
                 path, f"field_failed:{','.join(bad)}", fields)
            print(f"[{current}/{total}] {bot_name}  [{','.join(bad)}失败]  {elapsed:.0f}s")
            return None

        out_entry = {
            "id": eid,
            "bot_name": entry["bot_name"],
            "categories": entry.get("categories", []),
            "refer_category": entry.get("refer_category", ""),
            "round_count": entry.get("round_count", 0),
            "round_bucket": entry.get("round_bucket", ""),
            "character_profile": cp_zh.strip(),
            "user_profile": "无",
            "dialogue": dial_zh.strip(),
            "completion": comp_zh.strip(),
        }

        with _cnt_lock:
            written_now = written + 1
            written = written_now
            if path >= 3:
                via_fallback += 1
            current = len(done_ids) + written + failed

        _log(eid, bot_name, "ok", elapsed, agg_tok, MODEL, path, fields=fields)

        if not _shutdown_requested.is_set():
            avg = (time.time() - t_start) / written_now
            remaining = len(pending) - written_now - failed
            eta_min = avg * remaining / 60
            tag = " [FB]" if path >= 3 else ""
            print(f"[{current}/{total}] {eid} {bot_name}  {elapsed:.0f}s{tag}  "
                  f"seg={seg_cp + seg_dial + seg_comp}  "
                  f"tokens={agg_tok['total'] if agg_tok else 0}  "
                  f"ETA {eta_min:.0f}min")
        return out_entry

    # 独立写入线程
    mode = "a" if done_ids else "w"
    writer = _WriteWorker(str(output_path), mode)
    writer.start()

    pool = ThreadPoolExecutor(max_workers=CONCURRENCY + CONCURRENCY_FALLBACK)
    try:
        futures = {pool.submit(_process_one, e): e for e in pending}
        pending_futures = set(futures.keys())
        while pending_futures:
            if _shutdown_requested.is_set():
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                try:
                    ans = input("\n退出? (y/N): ").strip().lower()
                except EOFError:
                    ans = "y"
                finally:
                    signal.signal(signal.SIGINT, _on_shutdown)
                if ans == "y":
                    writer.stop()
                    log_fh.close()
                    os._exit(0)
                else:
                    _shutdown_requested.clear()
                    print("继续运行...", flush=True)
            done, pending_futures = cf_wait(
                pending_futures, timeout=1,
                return_when=FIRST_COMPLETED)
            for fut in done:
                if _shutdown_requested.is_set():
                    break
                result = fut.result()
                if result is not None:
                    writer.put(result)
    except KeyboardInterrupt:
        _shutdown_requested.set()
    finally:
        pool.shutdown(wait=False)
        writer.stop()
        log_fh.close()

    done_now = writer.count
    total_done = len(done_ids) + done_now
    write_errors = writer.error_count
    summary = f"本次写入 {done_now}，累计 {total_done}/{total}，失败 {failed}"
    if write_errors:
        summary += f"，写入错误 {write_errors}"
    if via_fallback:
        summary += f"（其中备用 API {via_fallback} 条）"
    print(f"\n完成 → {output_path}（{summary}）\n日志 → {log_path}")


if __name__ == "__main__":
    main()
