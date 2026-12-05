"""Original vector surgical illustrations driven by patient tree paths.

Only bronchovascular geometry is patient-derived. Lung silhouettes, fissures,
instruments, lymph nodes and staple icons are deliberately generic composition
layers and are not patient measurements or transection recommendations.
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon
from scipy.ndimage import gaussian_filter1d

from smartatlas.surgical_ontology import (
    MODEL_RLL_CLASSES, MODEL_RML_CLASSES, MODEL_ROOT_CLASS, model_segment_name,
)

COLORS = {"artery": "#b52d35", "vein": "#285f9e", "airway": "#168f91"}
PREFIX = {"artery": "A", "vein": "V", "airway": "B"}


def load_paths(case, structure):
    """Load full centerline paths and their labels without textbook assets."""
    graph = case.graphs[structure]
    data = np.load(graph["source"], allow_pickle=True)
    paths = [np.asarray(path, dtype=float) for path in data["paths"]]
    n_paths = len(paths)
    labels = np.asarray(data["edge_prediction"][:n_paths], dtype=int)
    if len(labels) != n_paths:
        raise ValueError("path/label count mismatch")
    return paths, labels


def project_points(points, physical_scale):
    """Anterior-style projection: patient right at image left, superior upward."""
    points = np.asarray(points, dtype=float) * np.asarray(physical_scale)
    return np.stack([-points[:, 0], points[:, 2]], axis=1)


def illustration_transform(cases, structures=("artery", "vein", "airway")):
    """Return a shared patient-specific 2D normalization for all three trees."""
    points = []
    for case in cases:
        for structure in structures:
            paths, labels = load_paths(case, structure)
            keep = np.isin(labels, MODEL_RLL_CLASSES + MODEL_RML_CLASSES + (MODEL_ROOT_CLASS,))
            for path, selected in zip(paths, keep):
                if selected and len(path):
                    points.append(project_points(path, case.physical_scale))
    if not points:
        raise ValueError("no patient paths available for illustration")
    points = np.concatenate(points)
    low, high = np.percentile(points, [1, 99], axis=0)
    center = (low + high) / 2
    scale = max(high - low) * 1.15
    return center, float(scale)


def normalized_path(path, case, transform, width=0.82, height=0.70, x0=0.10, y0=0.18):
    points = project_points(path, case.physical_scale)
    center, scale = transform
    normalized = (points - center) / scale
    return np.column_stack([
        x0 + 0.5 * width + normalized[:, 0] * width,
        y0 + 0.5 * height + normalized[:, 1] * height,
    ])


def smooth_path(points):
    points = np.asarray(points, dtype=float)
    if len(points) < 4:
        return points
    smoothed = gaussian_filter1d(points, sigma=0.65, axis=0, mode="nearest")
    smoothed[0], smoothed[-1] = points[0], points[-1]
    return smoothed


def lung_context(ax):
    """Generic operative-field silhouette, explicitly not a patient mask."""
    vertices = [
        (0.50, 0.96), (0.32, 0.92), (0.18, 0.76), (0.10, 0.55),
        (0.04, 0.31), (0.12, 0.15), (0.34, 0.10), (0.60, 0.12),
        (0.82, 0.20), (0.91, 0.40), (0.87, 0.68), (0.72, 0.88),
        (0.50, 0.96),
    ]
    codes = [MplPath.MOVETO] + [MplPath.CURVE3] * (len(vertices) - 2) + [MplPath.CLOSEPOLY]
    patch = PathPatch(MplPath(vertices, codes), facecolor="#f4e5df", edgecolor="#7a5b57",
                      linewidth=1.6, alpha=0.52, zorder=0)
    ax.add_patch(patch)
    ax.plot([0.16, 0.82], [0.70, 0.43], color="#a5827b", linewidth=1.0,
            linestyle=(0, (4, 3)), alpha=0.65, zorder=1)
    ax.plot([0.25, 0.84], [0.26, 0.56], color="#a5827b", linewidth=1.0,
            linestyle=(0, (4, 3)), alpha=0.65, zorder=1)
    ax.text(0.68, 0.91, "肺轮廓/裂隙为构图示意", fontsize=7.5, color="#876963")


def _stroke(ax, points, color, width, alpha=1.0, zorder=4):
    if len(points) < 2:
        return
    points = smooth_path(points)
    ax.plot(points[:, 0], points[:, 1], color="#563e40", linewidth=width + 1.1,
            alpha=alpha * 0.55, solid_capstyle="round", zorder=zorder)
    ax.plot(points[:, 0], points[:, 1], color=color, linewidth=width,
            alpha=alpha, solid_capstyle="round", zorder=zorder + 0.1)


def _airway_rings(ax, points, color):
    points = smooth_path(points)
    if len(points) < 5:
        return
    for index in np.linspace(1, len(points) - 2, min(6, len(points) - 2), dtype=int):
        tangent = points[index + 1] - points[index - 1]
        norm = np.linalg.norm(tangent)
        if norm < 1e-8:
            continue
        normal = np.asarray([-tangent[1], tangent[0]]) / norm * 0.006
        ax.plot([points[index, 0] - normal[0], points[index, 0] + normal[0]],
                [points[index, 1] - normal[1], points[index, 1] + normal[1]],
                color="#e2f0e9", linewidth=0.8, alpha=0.85, zorder=6)


def patient_tree(ax, case, structure, transform, labels=True, focus=None):
    """Draw original vector strokes from the selected patient's actual paths."""
    lung_context(ax)
    target_structure = focus or structure
    for current in ("artery", "vein", "airway"):
        paths, path_labels = load_paths(case, current)
        for path, class_id in zip(paths, path_labels):
            points = normalized_path(path, case, transform)
            is_target = class_id in MODEL_RLL_CLASSES
            is_preserved = class_id in MODEL_RML_CLASSES
            is_root = class_id == MODEL_ROOT_CLASS
            if current != target_structure:
                # Retain only relevant target/preserved/root context; do not
                # obscure the operative tree with two unrelated full trees.
                if not (is_target or is_preserved or is_root):
                    continue
                color, width, alpha = "#9a9b98", 0.65, 0.07
            elif is_target:
                color, width, alpha = COLORS[current], 3.0, 0.96
            elif is_preserved:
                color, width, alpha = "#34865d", 2.8, 0.94
            elif is_root:
                color, width, alpha = "#59676a", 4.2, 0.42
            else:
                color, width, alpha = COLORS[current], 0.75, 0.08
            _stroke(ax, points, color, width, alpha)
            if current == "airway" and current == target_structure and (is_target or is_preserved):
                _airway_rings(ax, points, color)
    if labels:
        patient_labels(ax, case, target_structure, transform)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.02, 0.95, "R", fontsize=9, fontweight="bold", color="#59474a")
    ax.text(0.94, 0.95, "L", fontsize=9, fontweight="bold", color="#59474a")
    ax.text(0.49, 0.97, "S", fontsize=8, color="#59474a")
    ax.text(0.49, 0.02, "I", fontsize=8, color="#59474a")


def patient_labels(ax, case, structure, transform):
    graph = case.graphs[structure]
    candidates = []
    for class_id in MODEL_RLL_CLASSES:
        selected = graph["nodes"][graph["node_labels"] == class_id]
        if len(selected):
            point = normalized_path(selected.mean(axis=0)[None, :], case, transform)[0]
            candidates.append((point, f"{PREFIX[structure]}{model_segment_name(class_id)[1:]}", COLORS[structure]))
    candidates.sort(key=lambda item: item[0][1])
    for index, (point, text, color) in enumerate(candidates):
        y = 0.20 + index * 0.13
        ax.annotate(text, xy=point, xytext=(0.88, y), fontsize=9, color=color,
                    fontweight="bold", ha="left", va="center",
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8,
                                "connectionstyle": "arc3,rad=0.12"})
    preserved = []
    for class_id in MODEL_RML_CLASSES:
        selected = graph["nodes"][graph["node_labels"] == class_id]
        if len(selected):
            preserved.append(normalized_path(selected.mean(axis=0)[None, :], case, transform)[0])
    if preserved:
        point = np.mean(preserved, axis=0)
        ax.annotate(f"保留{PREFIX[structure]}4/5", xy=point, xytext=(0.03, 0.72),
                    fontsize=8.5, color="#28734f", fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": "#28734f", "linewidth": 0.9})


def instrument(ax, kind="forceps"):
    """Draw generic surgical instruments away from patient-derived branch paths."""
    if kind == "stapler":
        ax.add_patch(FancyBboxPatch((0.05, 0.07), 0.25, 0.055,
                                   boxstyle="round,pad=0.008", facecolor="#7795a6",
                                   edgecolor="#344f5c", linewidth=1.2, zorder=10))
        ax.add_patch(Polygon([[0.25, 0.12], [0.43, 0.24], [0.45, 0.22], [0.29, 0.09]],
                             closed=True, facecolor="#c2d1d7", edgecolor="#344f5c", zorder=10))
        ax.add_patch(Polygon([[0.25, 0.07], [0.44, 0.18], [0.43, 0.20], [0.28, 0.11]],
                             closed=True, facecolor="#e4ecef", edgecolor="#344f5c", zorder=10))
        ax.add_patch(FancyBboxPatch((0.02, 0.025), 0.075, 0.09,
                                   boxstyle="round,pad=0.01", facecolor="#5e7d8d",
                                   edgecolor="#344f5c", zorder=10))
        ax.text(0.07, 0.16, "器械构图示意\n非击发位置", fontsize=7, color="#805353", ha="center")
    elif kind == "scissors":
        ax.plot([0.06, 0.29], [0.06, 0.26], color="#5d7380", linewidth=4,
                solid_capstyle="round", zorder=10)
        ax.plot([0.11, 0.30], [0.05, 0.21], color="#a8bac1", linewidth=3,
                solid_capstyle="round", zorder=10)
        ax.add_patch(Ellipse((0.055, 0.055), 0.065, 0.045, angle=35,
                             fill=False, edgecolor="#405c68", linewidth=2, zorder=10))
        ax.add_patch(Ellipse((0.13, 0.025), 0.065, 0.045, angle=35,
                             fill=False, edgecolor="#405c68", linewidth=2, zorder=10))
    else:
        ax.plot([0.05, 0.31], [0.06, 0.28], color="#607d89", linewidth=4,
                solid_capstyle="round", zorder=10)
        ax.plot([0.09, 0.31], [0.025, 0.25], color="#a9bdc3", linewidth=3,
                solid_capstyle="round", zorder=10)
        ax.plot([0.29, 0.34], [0.26, 0.31], color="#3c5d68", linewidth=2, zorder=10)
        ax.plot([0.30, 0.35], [0.24, 0.28], color="#3c5d68", linewidth=2, zorder=10)


def generic_nodes(ax, station):
    for x, y in [(0.19, 0.24), (0.24, 0.29), (0.20, 0.34)]:
        ax.add_patch(Ellipse((x, y), 0.045, 0.030, angle=20,
                             facecolor="#b8a5a0", edgecolor="#6e5652", linewidth=1.0, zorder=8))
    ax.annotate(f"No.{station}（示意，非本例分割）", xy=(0.22, 0.29), xytext=(0.03, 0.47),
                fontsize=7.5, color="#765953",
                arrowprops={"arrowstyle": "-", "color": "#765953", "linewidth": 0.8})
