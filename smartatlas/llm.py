"""GPT 多模态接口封装：图像 + 结构化 JSON 输出。

两个核心调用：
  - identify_structures：B1 基线用——不给任何先验，让模型自行识别并
    像素定位层面的解剖结构（检验"语义正确、像素漂移"）；
  - narrate_atlas：B3 系统用——给出分割模型已定位的结构清单（含像素
    位置），让模型只做命名确认、毗邻关系描述与教学注释。

所有输出强制 JSON schema，保证自动化评估可解析。
模型版本与参数逐条记录在返回的 meta 中（可复现性要求）。
"""

from __future__ import annotations

import base64
import io
import json
import os

import numpy as np
from openai import OpenAI

DEFAULT_MODEL = os.environ.get("SMARTATLAS_MODEL", "gpt-4o-mini")

IDENTIFY_SCHEMA = {
    "name": "identify_structures",
    "schema": {
        "type": "object",
        "properties": {
            "orientation_note": {"type": "string",
                                 "description": "模型声明的影像方位约定"},
            "structures": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "point": {"type": "array", "items": {"type": "number"},
                                  "description": "结构中心像素坐标 [x, y]，原点在图像左上"},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    },
                    "required": ["name", "point", "confidence"],
                },
            },
        },
        "required": ["orientation_note", "structures"],
    },
}

TEACHING_LEVELS = ["thoracic_inlet", "aortic_arch", "ap_window", "carina", "hilum"]

NARRATE_VIDEO_SCHEMA = {
    "name": "narrate_atlas_video",
    "schema": {
        "type": "object",
        "properties": {
            "levels": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "level": {"type": "string", "enum": TEACHING_LEVELS},
                        "frame_index": {"type": "integer",
                                        "description": "该层面估计帧号，第0帧为最足侧；找不到填-1"},
                        "found": {"type": "boolean"},
                        "structures": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string", "description": "标准解剖名称"},
                                    "adjacent_to": {"type": "array", "items": {"type": "string"}},
                                    "spatial_note": {"type": "string"},
                                    "teaching_note": {"type": "string"},
                                },
                                "required": ["name", "adjacent_to", "spatial_note", "teaching_note"],
                            },
                        },
                        "slice_summary": {"type": "string"},
                    },
                    "required": ["level", "frame_index", "found", "structures", "slice_summary"],
                },
            },
            "video_summary": {"type": "string"},
        },
        "required": ["levels", "video_summary"],
    },
}

NARRATE_SCHEMA = {
    "name": "narrate_atlas",
    "schema": {
        "type": "object",
        "properties": {
            "structures": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "标准解剖名称"},
                        "adjacent_to": {"type": "array", "items": {"type": "string"}},
                        "spatial_note": {"type": "string",
                                         "description": "相对方位描述，如'位于主动脉左后方'"},
                        "teaching_note": {"type": "string",
                                          "description": "面向住院医师的一句话教学要点"},
                    },
                    "required": ["name", "adjacent_to", "spatial_note", "teaching_note"],
                },
            },
            "slice_summary": {"type": "string", "description": "该层面的整体教学讲解"},
        },
        "required": ["structures", "slice_summary"],
    },
}


def _png_b64(rgb: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class AtlasLLM:
    def __init__(self, model: str | None = None):
        self.client = OpenAI()
        self.model = model or DEFAULT_MODEL

    def _call(self, system: str, user_text: str, rgb: np.ndarray, schema: dict) -> dict:
        import time
        last_err = None
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{_png_b64(rgb)}"}},
                        ]},
                    ],
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": schema["name"], **schema}},
                    temperature=0,
                )
                return {
                    "meta": {"model": resp.model, "usage": resp.usage.model_dump()},
                    "result": json.loads(resp.choices[0].message.content),
                }
            except Exception as e:
                last_err = e
                wait = 2 ** attempt * 5
                print(f"[llm] attempt {attempt + 1} failed ({type(e).__name__}), retry in {wait}s")
                time.sleep(wait)
        raise last_err

    def identify_structures(self, rgb: np.ndarray) -> dict:
        """B1 基线：纯 MLLM 识别并像素定位（无任何分割先验）。"""
        system, user = identify_prompts()
        return self._call(system, user, rgb, IDENTIFY_SCHEMA)

    def narrate_atlas(self, rgb: np.ndarray, located: list[dict],
                      touching_pairs: list[list[str]] | None = None,
                      nearest: dict[str, dict] | None = None) -> dict:
        """B3 系统：在分割模型已定位的结构基础上做命名讲解。

        prompt 文本与 DashScopeLLM/GeminiLLM.narrate_atlas 完全一致
        （跨模型协议一致，均由 narrate_prompts 生成）。
        """
        system, user = narrate_prompts(located, touching_pairs, nearest)
        return self._call(system, user, rgb, NARRATE_SCHEMA)


def narrate_prompts(located: list[dict],
                    touching_pairs: list[list[str]] | None = None,
                    nearest: dict[str, dict] | None = None) -> tuple[str, str]:
    """B3 narrate 协议的标准 prompt 文本（AtlasLLM / DashScopeLLM /
    GeminiLLM 共用，保证跨模型协议一致：同一输入事实清单逐字节相同）。

    located: [{"name": str, "centroid_px": [x, y]}, ...] 由分割后端给出。
    touching_pairs: 该层轮廓实际接触的结构对（几何引擎输出）。
    nearest: {name: {"nearest": str, "distance_voxels": float}} 最近邻事实，
        供无接触结构的方位描述使用。
        提供后，模型只允许从清单报告毗邻关系——空间关系的事实层
        由几何引擎负责，LLM 只负责语义讲解，这是解耦架构的核心设计。
    """
    system = ("你是一名影像解剖学教学专家，正在为住院医师制作患者特异性"
              "CT 解剖图谱。图像上的彩色轮廓是分割模型标出的解剖结构，"
              "位置与毗邻关系已由几何引擎确定（你不需要也不应该更改它们）。"
              "你的任务：确认每个结构的标准解剖名称，基于给定的毗邻清单"
              "描述空间关系，并给出一句教学要点。")
    listing = json.dumps(located, ensure_ascii=False, indent=1)
    user = ("该层面已由分割模型定位的结构清单（名称 + 中心像素坐标）：\n"
            f"{listing}\n")
    if touching_pairs is not None:
        pairs_text = json.dumps(touching_pairs, ensure_ascii=False)
        user += ("\n几何引擎判定为实际接触（毗邻）的结构对：\n"
                 f"{pairs_text}\n")
        if nearest:
            nearest_text = json.dumps(nearest, ensure_ascii=False)
            user += ("\n每个结构的最近邻及表面距离（体素）：\n"
                     f"{nearest_text}\n")
        user += ("\n规则：adjacent_to 只能从上列结构对中选取"
                 "（不得添加清单之外的结构；某结构不在任何对中则留空）；"
                 "spatial_note 结合中心像素坐标与最近邻事实描述相对方位"
                 "（无接触的结构也要说明它最靠近什么、大约多远）；"
                 "teaching_note 面向住院医师，"
                 "一句话指出该结构的辨认要领或临床意义。")
    else:
        user += ("\n请对每个结构输出毗邻结构、方位描述与教学要点，"
                 "并给出本层面的整体讲解。")
    return system, user


def identify_prompts() -> tuple[str, str]:
    """B1 identify 协议的标准 prompt 文本（AtlasLLM 与 DashScopeLLM 共用，
    保证跨模型协议一致）。"""
    system = ("你是一名影像解剖学专家。这是一张胸部 CT 轴位层面图像。"
              "请识别该层面可见的关键解剖结构，并给出每个结构中心在图像中的"
              "像素坐标。只标注你能明确辨认的结构，不确定的不要标注。")
    user = ("请输出：1) 影像方位约定；2) 结构清单，每项含标准解剖名称、"
            "中心像素坐标 [x, y]（图像左上角为原点）与置信度。")
    return system, user


def _extract_first_json(text: str) -> dict:
    """宽松解析：从模型自由文本中提取第一个 JSON 对象。

    DashScope 兼容端点的 Qwen2.5-VL 不支持 OpenAI 的
    response_format=json_schema 结构化输出，只能 prompt 强制 JSON，
    模型仍可能带前导/尾随散文，故用 raw_decode 截取首个对象。
    """
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


class DashScopeLLM:
    """Qwen2.5-VL（阿里云 DashScope OpenAI 兼容端点）的 B1 客户端。

    与 AtlasLLM.identify_structures 协议一致：同一 prompt 文本、同一
    返回结构（{"meta": {...}, "result": {...}}）。区别仅在：
      - base_url/api_key 指向 DashScope；
      - 不支持 json_schema response_format，改为 prompt 内强制 JSON
        + _extract_first_json 宽松解析；
      - meta 中额外记录 timestamp（批跑成本核算用）。
    """

    BASE_URL = os.environ.get(
        "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    def __init__(self, model: str = "qwen2.5-vl-72b-instruct"):
        self.client = OpenAI(base_url=self.BASE_URL,
                             api_key=os.environ["DASHSCOPE_API_KEY"])
        self.model = model

    def identify_structures(self, rgb: np.ndarray) -> dict:
        """B1 基线：纯 MLLM 识别并像素定位（无任何分割先验）。"""
        import time
        system, user = identify_prompts()
        # prompt 内强制 JSON schema 形态（替代 response_format）
        user += ("\n严格只输出一个 JSON 对象（不要任何额外文字），格式：\n"
                 '{"orientation_note": "...", "structures": '
                 '[{"name": "...", "point": [x, y], '
                 '"confidence": "high|medium|low"}, ...]}')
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
                print(f"[qwen] attempt {attempt + 1} failed "
                      f"({type(e).__name__}: {e}), retry in {wait}s")
                time.sleep(wait)
        raise last_err

    def narrate_atlas(self, rgb: np.ndarray, located: list[dict],
                      touching_pairs: list[list[str]] | None = None,
                      nearest: dict[str, dict] | None = None) -> dict:
        """B3 系统：在分割模型已定位的结构基础上做命名讲解。

        prompt 文本由 narrate_prompts 生成（与 AtlasLLM/GeminiLLM 一致）。
        """
        system, user = narrate_prompts(located, touching_pairs, nearest)
        return self._call(system, user, rgb, NARRATE_SCHEMA)


class GeminiLLM:
    """Google Gemini（google-genai SDK）的 B1 客户端。

    与 DashScopeLLM.identify_structures 协议一致：同一 identify_prompts
    文本、同一 prompt 内强制 JSON + _extract_first_json 宽松解析、同一
    返回结构（{"meta": {...}, "result": {...}}）。system 文本走
    GenerateContentConfig 的 system_instruction（语义等同 chat 的
    system 消息）。API 报错最多重试 2 次（成本控制）。
    """

    def __init__(self, model: str = "gemini-3.1-pro-preview"):
        from google import genai
        self.client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        self.model = model

    def identify_structures(self, rgb: np.ndarray) -> dict:
        """B1 基线：纯 MLLM 识别并像素定位（无任何分割先验）。"""
        import time
        from google.genai import types
        system, user = identify_prompts()
        # 与 DashScopeLLM 相同的 prompt 内强制 JSON schema 形态
        user += ("\n严格只输出一个 JSON 对象（不要任何额外文字），格式：\n"
                 '{"orientation_note": "...", "structures": '
                 '[{"name": "...", "point": [x, y], '
                 '"confidence": "high|medium|low"}, ...]}')
        buf = io.BytesIO()
        from PIL import Image
        Image.fromarray(rgb).save(buf, format="PNG")
        last_err = None
        for attempt in range(3):  # 最多重试 2 次
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=[user, types.Part.from_bytes(
                        data=buf.getvalue(), mime_type="image/png")],
                    config=types.GenerateContentConfig(
                        system_instruction=system, temperature=0),
                )
                usage = resp.usage_metadata
                return {
                    "meta": {"model": self.model,
                             "usage": {
                                 "prompt_tokens": getattr(usage, "prompt_token_count", None),
                                 "completion_tokens": getattr(usage, "candidates_token_count", None),
                                 "total_tokens": getattr(usage, "total_token_count", None),
                             } if usage else None,
                             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                    "result": _extract_first_json(resp.text),
                }
            except Exception as e:
                last_err = e
                if attempt >= 2:
                    break
                wait = min(2 ** attempt * 10, 60)
                print(f"[gemini] attempt {attempt + 1} failed "
                      f"({type(e).__name__}: {e}), retry in {wait}s")
                time.sleep(wait)
        raise last_err

    def narrate_atlas(self, rgb: np.ndarray, located: list[dict],
                      touching_pairs: list[list[str]] | None = None,
                      nearest: dict[str, dict] | None = None) -> dict:
        """B3 系统：在分割模型已定位的结构基础上做命名讲解。

        与 AtlasLLM.narrate_atlas 协议一致：同一 narrate_prompts 文本、
        同一输入事实清单（定位 + 毗邻对 + 最近邻）、同一返回结构
        （{"meta": {...}, "result": {...}}）、温度 0。
        结构化输出优先用 Gemini JSON 模式（response_mime_type +
        response_json_schema，此时 prompt 与 OpenAI 臂逐字节一致）；
        schema 不被接受时降级为 prompt 强制 JSON + _extract_first_json
        宽松解析。API 报错最多重试 2 次（成本控制）。
        """
        import time
        from google.genai import types
        system, user = narrate_prompts(located, touching_pairs, nearest)
        # 降级路径用的 prompt 内强制 JSON schema 形态（NARRATE_SCHEMA）
        user_forced = user + (
            "\n严格只输出一个 JSON 对象（不要任何额外文字），格式：\n"
            '{"structures": [{"name": "标准解剖名称", '
            '"adjacent_to": ["毗邻结构名", ...], '
            '"spatial_note": "相对方位描述", '
            '"teaching_note": "面向住院医师的一句话教学要点"}, ...], '
            '"slice_summary": "该层面的整体教学讲解"}')
        buf = io.BytesIO()
        from PIL import Image
        Image.fromarray(rgb).save(buf, format="PNG")
        # 三级降级：JSON 模式+schema -> JSON 模式 -> 纯 prompt 强制
        configs = [
            (user, types.GenerateContentConfig(
                system_instruction=system, temperature=0,
                response_mime_type="application/json",
                response_json_schema=NARRATE_SCHEMA["schema"])),
            (user_forced, types.GenerateContentConfig(
                system_instruction=system, temperature=0,
                response_mime_type="application/json")),
            (user_forced, types.GenerateContentConfig(
                system_instruction=system, temperature=0)),
        ]
        last_err = None
        for attempt in range(3):  # 最多重试 2 次
            try:
                text, config = configs[attempt]
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=[text, types.Part.from_bytes(
                        data=buf.getvalue(), mime_type="image/png")],
                    config=config,
                )
                usage = resp.usage_metadata
                try:
                    result = json.loads(resp.text)
                except Exception:
                    result = _extract_first_json(resp.text)
                return {
                    "meta": {"model": self.model,
                             "usage": {
                                 "prompt_tokens": getattr(usage, "prompt_token_count", None),
                                 "completion_tokens": getattr(usage, "candidates_token_count", None),
                                 "total_tokens": getattr(usage, "total_token_count", None),
                             } if usage else None,
                             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                             "structured_output_mode":
                                 ["json_schema", "json_mime", "prompt_forced"][attempt]},
                    "result": result,
                }
            except Exception as e:
                last_err = e
                if attempt >= 2:
                    break
                wait = min(2 ** attempt * 10, 60)
                print(f"[gemini] attempt {attempt + 1} failed "
                      f"({type(e).__name__}: {e}), retry in {wait}s")
                time.sleep(wait)
        raise last_err

    def narrate_atlas_unconstrained(self, rgb: np.ndarray) -> dict:
        """E5 端到端无约束对照臂：纯 CT 图 -> 完整图谱叙述（NARRATE_SCHEMA）。

        与 narrate_atlas（解耦臂）的关键区别：不提供任何几何事实
        （无定位清单、无毗邻对、无最近邻），模型完全凭图像自由生成
        结构名 + 毗邻关系 + 方位描述 + 教学句，用于检验解耦架构的必要性。
        结构化输出优先用 Gemini JSON 模式（response_mime_type +
        response_json_schema）；schema 不被接受时降级为 prompt 强制 JSON
        + _extract_first_json 宽松解析。API 报错最多重试 2 次（成本控制）。
        """
        import time
        from google.genai import types
        system = ("你是一名影像解剖学教学专家，正在为住院医师制作患者特异性"
                  "CT 解剖图谱。给你一张胸部 CT 轴位层面图像（标准阅片位："
                  "图像左侧为患者右侧，图像右侧为患者左侧）。请完全基于图像"
                  "内容，识别该层面可见的关键解剖结构，生成该教学层面的完整"
                  "图谱叙述。")
        user = ("严格只输出一个 JSON 对象（不要任何额外文字），格式：\n"
                '{"structures": [{"name": "标准解剖名称", '
                '"adjacent_to": ["毗邻结构名", ...], '
                '"spatial_note": "相对方位描述，如\'位于主动脉左后方\'", '
                '"teaching_note": "面向住院医师的一句话教学要点"}, ...], '
                '"slice_summary": "该层面的整体教学讲解"}\n'
                "规则：name 用规范解剖名称；adjacent_to 只列与该结构在图像上"
                "实际接触或紧邻的结构名称（必须也出现在 structures 的 name 中，"
                "无毗邻则留空数组）；spatial_note 描述该结构相对其他结构的方位；"
                "teaching_note 一句话指出辨认要领或临床意义。")
        buf = io.BytesIO()
        from PIL import Image
        Image.fromarray(rgb).save(buf, format="PNG")
        # 三级降级：JSON 模式+schema -> JSON 模式 -> 纯 prompt 强制
        configs = [
            types.GenerateContentConfig(
                system_instruction=system, temperature=0,
                response_mime_type="application/json",
                response_json_schema=NARRATE_SCHEMA["schema"]),
            types.GenerateContentConfig(
                system_instruction=system, temperature=0,
                response_mime_type="application/json"),
            types.GenerateContentConfig(
                system_instruction=system, temperature=0),
        ]
        last_err = None
        for attempt in range(3):  # 最多重试 2 次
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=[user, types.Part.from_bytes(
                        data=buf.getvalue(), mime_type="image/png")],
                    config=configs[attempt],
                )
                usage = resp.usage_metadata
                try:
                    result = json.loads(resp.text)
                except Exception:
                    result = _extract_first_json(resp.text)
                return {
                    "meta": {"model": self.model,
                             "usage": {
                                 "prompt_tokens": getattr(usage, "prompt_token_count", None),
                                 "completion_tokens": getattr(usage, "candidates_token_count", None),
                                 "total_tokens": getattr(usage, "total_token_count", None),
                             } if usage else None,
                             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                             "structured_output_mode":
                                 ["json_schema", "json_mime", "prompt_forced"][attempt]},
                    "result": result,
                }
            except Exception as e:
                last_err = e
                if attempt >= 2:
                    break
                wait = min(2 ** attempt * 10, 60)
                print(f"[gemini-e2e] attempt {attempt + 1} failed "
                      f"({type(e).__name__}: {e}), retry in {wait}s")
                time.sleep(wait)
        raise last_err


    def narrate_atlas_unconstrained_video(self, video_path: str,
                                          fps: float = 20.0) -> dict:
        """E6 端到端视频无约束对照臂：整段滚屏 CT 视频 -> 五教学层面图谱叙述。

        与 narrate_atlas_unconstrained（E5 图像臂）同源：逐层输出的
        structures/name/adjacent_to/spatial_note/teaching_note/slice_summary
        与 NARRATE_SCHEMA 结构一致，提示词语言与规则一致；区别在于输入为
        完整滚屏视频，模型须先自行定位五个经典教学层面（TEACHING_LEVELS）
        并自报帧号，再逐层自由生成叙述，不提供任何几何事实。
        视频优先走 Files API（client.files.upload，轮询至 ACTIVE，生成后
        删除）；上传失败降级为 inline bytes（<20MB 限制内）。显式指定采样
        帧率（默认 20fps = 构造视频原始帧率，即逐层全采样），记录于 meta。
        结构化输出三级降级（json_schema -> json_mime -> prompt_forced）与
        重试策略（最多 2 次重试、指数退避）同 E5。
        """
        import time
        from google.genai import types
        system = ("你是一名影像解剖学教学专家，正在为住院医师制作患者特异性"
                  "CT 解剖图谱。给你一段胸部 CT 轴位滚屏视频（肺窗；每帧对应"
                  "一个轴位层面，第 0 帧为最足侧层面，播放方向为足侧向头侧；"
                  "图像为原始扫描阵列方位，未旋转到标准阅片位）。请完全基于"
                  "视频内容，在视频中定位五个经典教学层面（thoracic_inlet "
                  "胸廓入口、aortic_arch 主动脉弓、ap_window 主肺动脉窗、"
                  "carina 气管隆突、hilum 肺门/四腔心），估计每个层面所在的"
                  "帧号，并对每个层面识别该层可见的关键解剖结构，生成该教学"
                  "层面的完整图谱叙述。")
        user = ("严格只输出一个 JSON 对象（不要任何额外文字），格式：\n"
                '{"levels": [{"level": "thoracic_inlet|aortic_arch|ap_window|'
                'carina|hilum", "frame_index": 整数（该层面估计帧号，第 0 帧为'
                '最足侧层面；找不到填 -1）, "found": true/false, '
                '"structures": [{"name": "标准解剖名称", '
                '"adjacent_to": ["毗邻结构名", ...], '
                '"spatial_note": "相对方位描述，如\'位于主动脉左后方\'", '
                '"teaching_note": "面向住院医师的一句话教学要点"}, ...], '
                '"slice_summary": "该层面的整体教学讲解"}, ...], '
                '"video_summary": "整段视频的整体教学讲解"}\n'
                "规则：五个层面按头侧到足侧顺序全部列出；找不到的层面 "
                "found=false、frame_index=-1、structures 留空数组；name 用"
                "规范解剖名称；adjacent_to 只列与该结构在图像上实际接触或"
                "紧邻的结构名称（必须也出现在同一层面 structures 的 name 中，"
                "无毗邻则留空数组）；spatial_note 描述该结构相对其他结构的"
                "方位；teaching_note 一句话指出辨认要领或临床意义。")
        # 三级降级：JSON 模式+schema -> JSON 模式 -> 纯 prompt 强制
        configs = [
            types.GenerateContentConfig(
                system_instruction=system, temperature=0,
                response_mime_type="application/json",
                response_json_schema=NARRATE_VIDEO_SCHEMA["schema"]),
            types.GenerateContentConfig(
                system_instruction=system, temperature=0,
                response_mime_type="application/json"),
            types.GenerateContentConfig(
                system_instruction=system, temperature=0),
        ]
        last_err = None
        for attempt in range(3):  # 最多重试 2 次
            try:
                video_part, upload_method = self._video_part(
                    video_path, fps, types)
                try:
                    resp = self.client.models.generate_content(
                        model=self.model,
                        contents=[user, video_part],
                        config=configs[attempt],
                    )
                finally:
                    self._cleanup_uploaded_files()
                usage = resp.usage_metadata
                try:
                    result = json.loads(resp.text)
                except Exception:
                    result = _extract_first_json(resp.text)
                return {
                    "meta": {"model": self.model,
                             "usage": {
                                 "prompt_tokens": getattr(usage, "prompt_token_count", None),
                                 "completion_tokens": getattr(usage, "candidates_token_count", None),
                                 "total_tokens": getattr(usage, "total_token_count", None),
                             } if usage else None,
                             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                             "video_input": {"path": video_path, "fps": fps,
                                             "upload_method": upload_method},
                             "structured_output_mode":
                                 ["json_schema", "json_mime", "prompt_forced"][attempt]},
                    "result": result,
                }
            except Exception as e:
                last_err = e
                if attempt >= 2:
                    break
                wait = min(2 ** attempt * 10, 60)
                print(f"[gemini-video] attempt {attempt + 1} failed "
                      f"({type(e).__name__}: {e}), retry in {wait}s")
                time.sleep(wait)
        raise last_err

    def _video_part(self, video_path: str, fps: float, types):
        """构造视频输入 Part：优先 Files API 上传（轮询 ACTIVE），失败降级
        inline bytes。返回 (part, upload_method 描述串)。上传成功的文件登记
        到 _pending_file_cleanup，由 _cleanup_uploaded_files 在生成后删除。"""
        try:
            import time as _t
            f = self.client.files.upload(file=video_path)
            t0 = _t.time()
            while getattr(f.state, "name", f.state) == "PROCESSING" \
                    and _t.time() - t0 < 300:
                _t.sleep(5)
                f = self.client.files.get(name=f.name)
            state = getattr(f.state, "name", f.state)
            if state != "ACTIVE":
                raise RuntimeError(f"uploaded file state={state}")
            self._pending_file_cleanup = getattr(
                self, "_pending_file_cleanup", []) + [f.name]
            part = types.Part.from_uri(file_uri=f.uri, mime_type="video/mp4")
            part.video_metadata = types.VideoMetadata(fps=fps)
            return part, "files_api"
        except Exception as e:
            with open(video_path, "rb") as fh:
                data = fh.read()
            part = types.Part.from_bytes(data=data, mime_type="video/mp4")
            part.video_metadata = types.VideoMetadata(fps=fps)
            return part, f"inline_bytes (files_api failed: {type(e).__name__}: {e})"

    def _cleanup_uploaded_files(self) -> None:
        """删除通过 Files API 上传的临时文件（尽力而为，不抛异常）。"""
        for name in getattr(self, "_pending_file_cleanup", []):
            try:
                self.client.files.delete(name=name)
            except Exception as e:
                print(f"[gemini-video] file cleanup failed for {name}: {e}")
        self._pending_file_cleanup = []
