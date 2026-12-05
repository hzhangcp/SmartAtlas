"""端到端演示：滚屏 MP4 -> 重建伪容积 -> TS 分割 -> 自动选关键层面 -> 中文标注图谱。

这是"视频输入"产品形态的全流程：不给系统 DICOM/nii，只给视频。
用法：PYTHONPATH=. .venv/bin/python tools/run_video_atlas.py <video.mp4> [out_dir]
输出：out_dir/<视频名>_z<层号>.png（五层面标注图）+ masks/（TS 掩码）
"""

import os
import sys

import nibabel as nib

from smartatlas.atlas_pipeline import load_case, select_key_slices
from smartatlas.slice_render import render_labeled_slice
from smartatlas.vocab import CANONICAL
from tools.run_ts_video_recon import video_to_volume, recon_is_display_fixed, ROI_SUBSET


def main():
    video_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data/video_atlas_demo"
    name = os.path.splitext(os.path.basename(video_path))[0]
    os.makedirs(out_dir, exist_ok=True)

    recon = os.path.join(out_dir, f"_recon_{name}.nii.gz")
    ts_dir = os.path.join(out_dir, "masks", name)

    if not os.path.exists(os.path.join(ts_dir, "trachea.nii.gz")):
        if not os.path.exists(recon):
            print(f"[1/3] 视频解码堆叠为伪容积: {recon}")
            # 真实录屏帧为阅片位显示方向，重排为 (R,A,S) 体素布局，
            # 否则 affine 声称方向与真实解剖差一个镜像，TS 肺叶左右判反
            video_to_volume(video_path, recon, display_oriented=True)
        print("[2/3] TotalSegmentator 分割 ...")
        from totalsegmentator.python_api import totalsegmentator
        totalsegmentator(recon, ts_dir, roi_subset=ROI_SUBSET, quiet=True)
    else:
        print("已有缓存掩码，跳过重建与分割")

    print("[3/3] 选关键层面 + 渲染标注图 ...")
    ct, masks, affine = load_case(recon, ts_dir, "ts")
    slices = select_key_slices(masks, affine)
    labels = {k: v["zh"] for k, v in CANONICAL.items()}
    # (R,A,S) 修正容积渲染时需旋转回阅片位；旧缓存容积（帧直堆）本身即是阅片位
    rotate = recon_is_display_fixed(recon)

    from PIL import Image
    for s in slices:
        z = s["slice"]
        mask_slices = {n: m[:, :, z] for n, m in masks.items()}
        rgb = render_labeled_slice(ct[:, :, z], mask_slices, labels, "video",
                                   rotate_radiological=rotate)
        out_png = os.path.join(out_dir, f"{name}_z{z:04d}_{s['anchor']}.png")
        Image.fromarray(rgb).save(out_png)
        print(f"  {s['anchor_zh']} -> slice {z} -> {out_png}")
    print("done")


if __name__ == "__main__":
    main()
