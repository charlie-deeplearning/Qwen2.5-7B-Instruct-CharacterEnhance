#!/usr/bin/env python3
"""Convert a jsonl file to a json file (a JSON array)."""

import json
from pathlib import Path


def jsonl_to_json(jsonl_path: str | Path, json_path: str | Path) -> None:
    """Read a jsonl file and write as a JSON array file."""
    jsonl_path = Path(jsonl_path)
    json_path = Path(json_path)

    json_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Done: {len(records)} records, {jsonl_path} -> {json_path}")


def _find_root() -> Path:
    """Find CharacterEnhance root dir, robust to IDE execution.

    Tries __file__ first; falls back to cwd and walking up to find
    a known marker (explore/ directory).
    """
    # Try __file__ (works from CLI and most IDEs)
    try:
        p = Path(__file__).resolve().parent.parent
        if (p / "explore").is_dir():
            return p
    except NameError:
        pass

    # Walk up from cwd (fallback for exec / interactive consoles)
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        if (parent / "explore").is_dir():
            return parent

    # Last resort
    return cwd


if __name__ == "__main__":
    root = _find_root()
    src = root / "construct_prompt" / "bin" / "pippa_deduped_extracted_en.jsonl"
    dst = root / "explore" / "bin" / "pippa_deduped_extracted_en.json"
    src_zh = root / "construct_prompt" / "bin" / "pippa_deduped_extracted_zh.jsonl"
    dst_zh = root / "explore" / "bin" / "pippa_deduped_extracted_zh.json"
    print(f"Root: {root}")
    jsonl_to_json(src, dst)
    jsonl_to_json(src_zh, dst_zh)

    # prompt 文件
    src_prompt_en = root / "construct_prompt" / "prompt" / "prompt_en.jsonl"
    dst_prompt_en = root / "explore" / "bin" / "prompt_en.json"
    src_prompt_zh = root / "construct_prompt" / "prompt" / "prompt_zh.jsonl"
    dst_prompt_zh = root / "explore" / "bin" / "prompt_zh.json"
    jsonl_to_json(src_prompt_en, dst_prompt_en)
    jsonl_to_json(src_prompt_zh, dst_prompt_zh)