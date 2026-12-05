"""解剖结构词汇表：统一两套数据集的命名差异，定义教学用规范名与层级父级。

- TotalSegmentator: 下划线小写（lung_upper_lobe_left）
- RadGenome: SAT 输出，空格小写（left lung upper lobe），另有 generic 名
  （lung upper lobe = 左右并集，IoU≈0.97，验证于 valid_1000_a_1）

CANONICAL 是系统内部的规范键；display_zh 为图谱展示名；
parent 用于命名评估的"部分正确"判定（如 左上叶 -> 肺上叶 给部分分）。
"""

# canonical: {ts_name, rg_name, display_zh, parent}
CANONICAL = {
    "lung_upper_lobe_left":   {"ts": "lung_upper_lobe_left",   "rg": "left lung upper lobe",   "zh": "左肺上叶",   "parent": "lung_left"},
    "lung_lower_lobe_left":   {"ts": "lung_lower_lobe_left",   "rg": "left lung lower lobe",   "zh": "左肺下叶",   "parent": "lung_left"},
    "lung_upper_lobe_right":  {"ts": "lung_upper_lobe_right",  "rg": "right lung upper lobe",  "zh": "右肺上叶",   "parent": "lung_right"},
    "lung_middle_lobe_right": {"ts": "lung_middle_lobe_right", "rg": "right lung middle lobe", "zh": "右肺中叶",   "parent": "lung_right"},
    "lung_lower_lobe_right":  {"ts": "lung_lower_lobe_right",  "rg": "right lung lower lobe",  "zh": "右肺下叶",   "parent": "lung_right"},
    "trachea":                {"ts": "trachea",                "rg": "trachea",                "zh": "气管",       "parent": "airway"},
    "bronchi":                {"ts": None,                     "rg": "bronchie",               "zh": "支气管",     "parent": "airway"},
    "heart":                  {"ts": "heart",                  "rg": "heart",                  "zh": "心脏",       "parent": None},
    "aorta":                  {"ts": "aorta",                  "rg": "aorta",                  "zh": "主动脉",     "parent": "great_vessel"},
    "pulmonary_artery":       {"ts": None,                     "rg": "pulmonary artery",       "zh": "肺动脉",     "parent": "great_vessel"},
    "pulmonary_vein":         {"ts": "pulmonary_vein",         "rg": "pulmonary vein",         "zh": "肺静脉",     "parent": "great_vessel"},
    "superior_vena_cava":     {"ts": "superior_vena_cava",     "rg": "superior vena cava",     "zh": "上腔静脉",   "parent": "great_vessel"},
    "esophagus":              {"ts": "esophagus",              "rg": "esophagus",              "zh": "食管",       "parent": None},
    "spinal_cord":            {"ts": "spinal_cord",            "rg": "spinal cord",            "zh": "脊髓",       "parent": None},
    "sternum":                {"ts": "sternum",                "rg": "manubrium of sternum",   "zh": "胸骨",       "parent": "bone"},
    # vertebrae 为特殊项：rg 数据按单节椎体存储（thoracic vertebrae 1 (t1) 等），
    # 加载时按文件名模式合并为并集；ts 数据同理（vertebrae_T1 等）
    "vertebrae":              {"ts": None,                     "rg": None,                     "zh": "脊柱",       "parent": "bone"},

    # —— 临床教学扩展集（胸部经典五层面所需）——
    "brachiocephalic_trunk":      {"ts": "brachiocephalic_trunk",      "rg": "brachiocephalic trunk",        "zh": "头臂干",     "parent": "great_vessel"},
    "common_carotid_left":        {"ts": "common_carotid_artery_left", "rg": "left common carotid artery",   "zh": "左颈总动脉", "parent": "great_vessel"},
    "common_carotid_right":       {"ts": "common_carotid_artery_right","rg": "right common carotid artery",  "zh": "右颈总动脉", "parent": "great_vessel"},
    "subclavian_artery_left":     {"ts": "subclavian_artery_left",     "rg": "left subclavian artery",       "zh": "左锁骨下动脉", "parent": "great_vessel"},
    "subclavian_artery_right":    {"ts": "subclavian_artery_right",    "rg": "right subclavian artery",      "zh": "右锁骨下动脉", "parent": "great_vessel"},
    "brachiocephalic_vein_left":  {"ts": "brachiocephalic_vein_left",  "rg": "left brachiocephalic vein",    "zh": "左头臂静脉", "parent": "great_vessel"},
    "brachiocephalic_vein_right": {"ts": "brachiocephalic_vein_right", "rg": "right brachiocephalic vein",   "zh": "右头臂静脉", "parent": "great_vessel"},
    "ascending_aorta":            {"ts": None,                         "rg": "heart ascending aorta",        "zh": "升主动脉",   "parent": "great_vessel"},
    "inferior_vena_cava":         {"ts": "inferior_vena_cava",         "rg": "inferior vena cava",           "zh": "下腔静脉",   "parent": "great_vessel"},
    "atrium_left":                {"ts": None,                         "rg": "left heart atrium",            "zh": "左心房",     "parent": "heart"},
    "atrium_right":               {"ts": None,                         "rg": "right heart atrium",           "zh": "右心房",     "parent": "heart"},
    "ventricle_left":             {"ts": None,                         "rg": "left heart ventricle",         "zh": "左心室",     "parent": "heart"},
    "ventricle_right":            {"ts": None,                         "rg": "right heart ventricle",        "zh": "右心室",     "parent": "heart"},
    "thyroid":                    {"ts": "thyroid_gland",              "rg": "thyroid gland",                "zh": "甲状腺",     "parent": None},
    "thymus":                     {"ts": None,                         "rg": "thymus",                       "zh": "胸腺",       "parent": None},
    # 派生结构（无独立掩码文件，由 trachea + bronchie 几何推导，见 load_case）
    "main_bronchus_left":         {"ts": None,                         "rg": "__derive__",                   "zh": "左主支气管", "parent": "airway"},
    "main_bronchus_right":        {"ts": None,                         "rg": "__derive__",                   "zh": "右主支气管", "parent": "airway"},
}

# 胸部 CT 教学经典五层面（临床标准），几何定义在 select_key_slices 中实现
ANCHOR_DEFINITIONS = {
    "thoracic_inlet": {"kind": "thoracic_inlet", "zh": "胸廓入口层面"},
    "aortic_arch":    {"kind": "aortic_arch",    "zh": "主动脉弓层面"},
    "ap_window":      {"kind": "ap_window",      "zh": "主肺动脉窗层面"},
    "carina":         {"kind": "carina",         "zh": "气管分叉（隆突）层面"},
    "hilum_heart":    {"kind": "max_area", "structure": "heart", "zh": "肺门与四腔心层面"},
}


def mask_name(canonical: str, dataset: str) -> str | None:
    """规范名 -> 数据集对应的掩码文件名（不含扩展名）。"""
    return CANONICAL[canonical].get(dataset)
