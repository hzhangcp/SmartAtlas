"""R5（审计 2026-10-06）：Dice 结果 bootstrap 留存脚本。

复现登记表三组数字（全部为病例级 bootstrap，seed=42，10,000 次重采样，
重采样单位 = 病例，统计量 = 病例 mean_dice 的均值）：

  A-S-1  原生体积 Dice（n=100，data/ts_infer/_dice_summary.csv 的 mean_dice
         列，13 结构宏平均）：论文 0.845 [0.831, 0.857]
  A-S-2  视频伪体 Dice（n=20，data/ts_video_recon/_dice_summary.csv 的
         mean_dice 列，22 结构宏平均）：论文 0.682 [0.606, 0.742]
  A-S-3  同 13 结构集配对重算（视频 20 例 ⊂ 原生 100 例；逐病例对 13 个
         共有结构重新宏平均，不用 CSV 预置 mean_dice）：
         视频侧 0.7496、原生同 20 例 0.8549、原生 100 例 0.8447、
         配对差（原生−视频）0.105，配对 bootstrap [0.071, 0.152]

用法：PYTHONPATH=. .venv/bin/python tools/dice_bootstrap.py
输出：stdout（不写文件；数字供登记表/论文核对）。
"""

import csv

import numpy as np

SEED = 42
N_BOOT = 10_000

NATIVE_CSV = "data/ts_infer/_dice_summary.csv"
VIDEO_CSV = "data/ts_video_recon/_dice_summary.csv"


def load_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    structs = [c for c in rows[0] if c not in ("case", "mean_dice")]
    return rows, structs


def boot_ci_mean(x):
    """病例级 bootstrap：重采样病例，统计量=均值，2.5/97.5 百分位 CI。
    每个统计量用全新的 default_rng(SEED)（与原始计算口径一致——经验证
    A-S-1/A-S-2 四端点在此口径下与论文逐位一致；共用 rng 顺序消耗会偏）。"""
    rng = np.random.default_rng(SEED)
    x = np.asarray(x, float)
    ds = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ds[i] = rng.choice(x, len(x), replace=True).mean()
    return [round(float(np.percentile(ds, 2.5)), 3),
            round(float(np.percentile(ds, 97.5)), 3)]


def boot_ci_paired_diff(d):
    rng = np.random.default_rng(SEED)
    d = np.asarray(d, float)
    ds = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ds[i] = rng.choice(d, len(d), replace=True).mean()
    return [round(float(np.percentile(ds, 2.5)), 3),
            round(float(np.percentile(ds, 97.5)), 3)]


def main():
    nat_rows, nat_structs = load_csv(NATIVE_CSV)
    vid_rows, vid_structs = load_csv(VIDEO_CSV)
    core13 = [s for s in nat_structs if s in vid_structs]
    print(f"原生 n={len(nat_rows)} 结构数={len(nat_structs)}；"
          f"视频 n={len(vid_rows)} 结构数={len(vid_structs)}；"
          f"共有核心结构数={len(core13)}")

    # ---- A-S-1：原生 100 例，CSV 预置 mean_dice（13 结构）
    x = [float(r["mean_dice"]) for r in nat_rows]
    print("\n[A-S-1] 原生体积 Dice（n=100，mean_dice 列）")
    print(f"  mean={np.mean(x):.4f}  boot CI={boot_ci_mean(x)}"
          f"  （论文 0.845 [0.831, 0.857]）")

    # ---- A-S-2：视频 20 例，CSV 预置 mean_dice（22 结构）
    x = [float(r["mean_dice"]) for r in vid_rows]
    print("\n[A-S-2] 视频伪体 Dice（n=20，mean_dice 列）")
    print(f"  mean={np.mean(x):.4f}  boot CI={boot_ci_mean(x)}"
          f"  （论文 0.682 [0.606, 0.742]）")

    # ---- A-S-3：同 13 结构集配对重算
    nat_by_case = {r["case"]: r for r in nat_rows}
    vid_cases = [r["case"] for r in vid_rows]
    assert all(c in nat_by_case for c in vid_cases), "视频例应全部 ⊂ 原生例"
    v13 = [np.mean([float(r[s]) for s in core13]) for r in vid_rows]
    n20 = [np.mean([float(nat_by_case[c][s]) for s in core13]) for c in vid_cases]
    n100 = [np.mean([float(r[s]) for s in core13]) for r in nat_rows]
    d = np.asarray(n20) - np.asarray(v13)
    print("\n[A-S-3] 同 13 结构集配对重算（逐病例宏平均重算，不用预置列）")
    print(f"  视频侧限 13 类（n=20） mean={np.mean(v13):.4f}  （论文 0.7496）")
    print(f"  原生同 20 例 13 类      mean={np.mean(n20):.4f}  （论文 0.8549）")
    print(f"  原生 100 例 13 类       mean={np.mean(n100):.4f}  （论文 0.8447）")
    print(f"  配对差（原生−视频） mean={d.mean():.4f}"
          f"  配对 boot CI={boot_ci_paired_diff(d)}"
          f"  （论文 0.105 [0.071, 0.152]）")
    print(f"\nbootstrap 参数：seed={SEED}, n_boot={N_BOOT}, "
          f"单位=病例, 统计量=均值, 百分位 2.5/97.5")


if __name__ == "__main__":
    main()
