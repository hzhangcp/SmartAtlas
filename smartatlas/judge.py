"""LLM 裁判层（自动化评估框架第二层）：对 B3 教学注释做结构化评分。

裁判输入 = B3 输出 + 提供给叙述者的几何事实（定位清单 + 毗邻对），
因此"准确性"评的是 B3 输出与系统已知事实的一致性 + 解剖学常识正确性；
不涉及像素定位（那由第一层银标准核验）。

每个层面输出三个 1-5 分维度 + 问题清单，供与专家抽样人评做一致性验证。
"""

from __future__ import annotations

import json

from openai import OpenAI

JUDGE_SCHEMA = {
    "name": "judge_atlas_slice",
    "schema": {
        "type": "object",
        "properties": {
            "accuracy": {"type": "integer", "minimum": 1, "maximum": 5,
                         "description": "解剖学准确性：命名、方位、毗邻描述与给定事实及解剖常识一致"},
            "completeness": {"type": "integer", "minimum": 1, "maximum": 5,
                             "description": "完整性：该层重要结构是否均有讲解，无遗漏"},
            "teaching_quality": {"type": "integer", "minimum": 1, "maximum": 5,
                                 "description": "教学适切性：要点是否有助于住院医师辨认结构"},
            "issues": {"type": "array", "items": {"type": "string"},
                       "description": "发现的具体错误或不妥，无则空列表"},
        },
        "required": ["accuracy", "completeness", "teaching_quality", "issues"],
    },
}


def judge_prompts(narration: dict, located: list[dict],
                  touching_pairs: list[list[str]]) -> tuple[str, str]:
    """裁判协议的标准 prompt 文本（AtlasJudge 与 Gemini 裁判共用，
    保证跨评委协议一致：rubric 与锚点逐字节相同，只换模型不换题目）。"""
    system = ("你是一名严格的影像解剖学评审专家。下面是一套自动生成 CT 解剖"
              "图谱中某一个层面的输出，以及生成时系统已确认的几何事实"
              "（结构定位与毗邻关系）。请按 rubric 评分："
              "5=无可挑剔，4= minor 瑕疵不影响使用，3= 有错误或明显遗漏，"
              "2= 多处错误，1= 不可用。评分时区分：与给定事实矛盾（严重）、"
              "解剖学常识错误（严重）、表述笼统无信息（轻微）。")
    user = json.dumps({
        "几何事实_定位": located,
        "几何事实_毗邻对": touching_pairs,
        "图谱输出": narration,
    }, ensure_ascii=False, indent=1)
    return system, user


class AtlasJudge:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model

    def judge_slice(self, narration: dict, located: list[dict],
                    touching_pairs: list[list[str]]) -> dict:
        """评审单个层面的 B3 输出。

        narration: narrate_atlas 的 result；located/touching_pairs 为当时的输入事实。
        """
        system, user = judge_prompts(narration, located, touching_pairs)
        import time
        last_err = None
        for attempt in range(4):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": JUDGE_SCHEMA["name"], **JUDGE_SCHEMA}},
                    temperature=0,
                )
                return {"meta": {"model": resp.model, "usage": resp.usage.model_dump()},
                        "result": json.loads(resp.choices[0].message.content)}
            except Exception as e:
                last_err = e
                wait = 2 ** attempt * 5
                print(f"[judge] attempt {attempt + 1} failed ({type(e).__name__}), retry in {wait}s")
                time.sleep(wait)
        raise last_err
