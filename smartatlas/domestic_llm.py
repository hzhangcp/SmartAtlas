"""国产 LLM narrator 客户端（K4：DeepSeek / Qwen-VL，OpenAI 兼容端点）。

新文件，不改动 smartatlas/llm.py 任何已有代码（K4 约束）；
prompt 由 narrate_prompts 生成（与 v3 三臂逐字节一致），返回结构相同
（{"meta": {...}, "result": {...}}）。结构化输出：国产端点 json_schema
支持不一，统一 prompt 内强制 JSON + _extract_first_json 宽松解析
（沿用 DashScopeLLM 的处理方式）。
"""
from __future__ import annotations

import os
import time

import numpy as np
from openai import OpenAI

from smartatlas.llm import (NARRATE_SCHEMA, _extract_first_json, _png_b64,
                            narrate_prompts)


class DomesticNarratorLLM:
    """OpenAI 兼容端点的 B3 narrator 客户端（DeepSeek / DashScope 通用）。"""

    def __init__(self, base_url: str, api_key_env: str, model: str):
        self.client = OpenAI(base_url=base_url, api_key=os.environ[api_key_env])
        self.model = model

    def narrate_atlas(self, rgb: np.ndarray, located: list[dict],
                      touching_pairs: list[list[str]] | None = None,
                      nearest: dict[str, dict] | None = None) -> dict:
        system, user = narrate_prompts(located, touching_pairs, nearest)
        # prompt 内强制 JSON schema 形态（替代 response_format，与 DashScope 臂一致）
        user += ("\n严格只输出一个 JSON 对象（不要任何额外文字），格式：\n"
                 '{"slice_summary": "...", "structures": '
                 '[{"name": "...", "adjacent_to": ["..."], '
                 '"spatial_note": "...", "teaching_note": "..."}, ...]}')
        last_err = None
        for attempt in range(6):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": [
                            {"type": "text", "text": user},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{_png_b64(rgb)}"}},
                        ]},
                    ],
                    temperature=0,
                )
                content = resp.choices[0].message.content
                return {
                    "meta": {"model": resp.model,
                             "usage": resp.usage.model_dump() if resp.usage else None,
                             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                    "result": _extract_first_json(content),
                }
            except Exception as e:
                last_err = e
                wait = min(2 ** attempt * 5, 120)
                print(f"[{self.model}] attempt {attempt + 1} failed "
                      f"({type(e).__name__}: {e}), retry in {wait}s")
                time.sleep(wait)
        raise last_err


def deepseek_narrator(model: str = "deepseek-flash") -> DomesticNarratorLLM:
    """DeepSeek 官方 API。deepseek-flash（V4.1-Flash）支持 text+image 输入，
    与 v3 协议（含渲染图）对齐；deepseek-v4-pro 为纯文本，不适用。"""
    return DomesticNarratorLLM("https://api.deepseek.com",
                               "DEEPSEEK_API_KEY", model)


def qwen_narrator(model: str = "qwen3-vl-plus") -> DomesticNarratorLLM:
    """阿里云百炼 DashScope。qwen3-vl-plus 为当前 VL 旗舰（2025-12-19），
    与产品拟用平台一致；qwen3-max 为纯文本，不适用 B3 含图协议。"""
    return DomesticNarratorLLM(
        os.environ.get("DASHSCOPE_BASE_URL",
                       "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "DASHSCOPE_API_KEY", model)
