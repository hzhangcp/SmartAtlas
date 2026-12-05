"""生成独立测试集随机实际 TS 输出示例；不重跑模型，不改变病例选择。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from paper1.supplement.gen_supplement import tex_escape
from smartatlas.atlas_pipeline import load_case, select_key_slices
from tools.make_figures import (
    _atlas_card, _compose_cards, _emphasize_red_leaders, _shared_crop_box,
)

ROOT = Path("data/holdout_a")
ASSETS = Path("paper1/supplement/assets")
OUT = Path("paper1/supplement/gen/s5b_holdout_gallery.tex")
SEED = 42


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    rng = np.random.default_rng(SEED)
    cases = sorted(rng.choice(sorted(manifest["cases"]), 2, replace=False).tolist())
    records = []
    fragments = ["% Random actual-TS outputs; do not select by richness or score."]
    for case in cases:
        ct, masks, affine = load_case(
            str(ROOT / "fixed_input" / f"{case}.nii.gz"),
            str(ROOT / "ts_infer" / case), "ts")
        selected = select_key_slices(masks, affine)
        narration = json.loads((ROOT / "volume" / f"{case}.json").read_text())
        by_anchor = {row["anchor"]: row for row in narration["slices"]}
        box = _shared_crop_box(ct, [s["slice"] for s in selected],
                               rotate_radiological=True)
        cards = []
        summaries = []
        for item in selected:
            z = int(item["slice"])
            anchor = item["anchor"]
            mask_slices = {name: m[:, :, z] for name, m in masks.items()}
            card = _atlas_card(ct[:, :, z], mask_slices, anchor, chip_font=48,
                               window="lung", rotate_radiological=True,
                               crop_box=box, adaptive_font=False)
            cards.append(_emphasize_red_leaders(card))
            row = by_anchor[anchor]
            summaries.append({"anchor": anchor, "slice": z,
                              "summary": row["llm"]["result"].get("slice_summary", "")})
        grid = _compose_cards(cards, ncols=3)
        filename = f"holdout_case_{case}.png"
        Image.fromarray(grid).save(ASSETS / filename, dpi=(300, 300))
        records.append({"case": case, "figure": filename, "levels": summaries})
        fragments.append(f"\\subsection{{Random case \\texttt{{{tex_escape(case)}}}}}\n")
        fragments.append("\\begin{center}")
        fragments.append(f"\\includegraphics[width=\\textwidth]{{assets/{filename}}}")
        fragments.append("\\end{center}")
        fragments.append("\\noindent Actual TotalSegmentator masks and the frozen SmartAtlas output are shown; no reference masks or richness/score-based selection were used. The following are the corresponding unedited LLM \\texttt{slice\\_summary} fields. They are presented for audit, not as verified teaching text.\n")
        fragments.append("\\begin{itemize}")
        for row in summaries:
            anchor = tex_escape(row["anchor"].replace("_", " "))
            summary = tex_escape(row["summary"].replace("\n", " "))
            fragments.append(f"\\item \\textbf{{{anchor}, slice {row['slice']}:}} {summary}")
        fragments.append("\\end{itemize}\n")
    OUT.write_text("\n".join(fragments) + "\n")
    (ASSETS / "holdout_gallery_index.json").write_text(
        json.dumps({"seed": SEED, "selection": "simple random without replacement from the 50 frozen independent cases; no outcome/richness filtering", "cases": records}, ensure_ascii=False, indent=2) + "\n")
    print("random independent cases:", cases)


if __name__ == "__main__":
    main()
