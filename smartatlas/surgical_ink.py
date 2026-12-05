"""Monochrome ink-style surgical illustrations from patient-specific paths.

This is an original drawing layer inspired by monochrome surgical textbooks;
no textbook bitmap is loaded. Geometry comes from the current patient. Paper
texture, lung outline, instruments and node icons are generic composition.
"""

from __future__ import annotations

import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch, Polygon

from smartatlas.surgical_drawing import load_paths, normalized_path, smooth_path
from smartatlas.surgical_ontology import (
    MODEL_RLL_CLASSES, MODEL_RML_CLASSES, MODEL_ROOT_CLASS, model_segment_name,
)

PREFIX = {"artery": "A", "vein": "V", "airway": "B"}


def rough_path(points, seed=0, amount=0.0012):
    """Subtle deterministic pen wobble without changing path endpoints."""
    points = smooth_path(points)
    if len(points) < 3:
        return points
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, amount, points.shape)
    noise = np.convolve(noise[:, 0], [0.25, 0.5, 0.25], mode="same")
    noise_y = np.convolve(noise, [0.25, 0.5, 0.25], mode="same")
    # Use one smooth noise series per axis; preserve both endpoints.
    result = points.copy()
    result[1:-1, 0] += noise[1:-1]
    result[1:-1, 1] += noise_y[1:-1]
    return result


def ink_lung(ax, seed=42):
    vertices = [
        (0.49, 0.96), (0.30, 0.92), (0.16, 0.76), (0.08, 0.55),
        (0.035, 0.30), (0.12, 0.14), (0.34, 0.10), (0.60, 0.12),
        (0.82, 0.20), (0.91, 0.40), (0.87, 0.68), (0.72, 0.88),
        (0.49, 0.96),
    ]
    path = MplPath(vertices, [MplPath.MOVETO] + [MplPath.CURVE3] * 11 + [MplPath.CLOSEPOLY])
    ax.add_patch(PathPatch(path, facecolor="#f3f1ec", edgecolor="#302d2b",
                           linewidth=1.25, zorder=0))
    rng = np.random.default_rng(seed)
    candidates = rng.uniform([0.04, 0.11], [0.90, 0.94], size=(650, 2))
    inside = candidates[path.contains_points(candidates)]
    ax.scatter(inside[:, 0], inside[:, 1], s=rng.uniform(0.15, 0.8, len(inside)),
               c="#6b625c", alpha=0.18, edgecolors="none", zorder=1)
    # Fissures are generic visual guides, not patient-segmented structures.
    for xs, ys in [([0.15, 0.82], [0.70, 0.43]), ([0.24, 0.84], [0.26, 0.56])]:
        ax.plot(xs, ys, color="#665d58", linewidth=0.65,
                linestyle=(0, (2, 2)), alpha=0.72, zorder=2)
    ax.text(0.64, 0.91, "肺轮廓/裂隙为构图示意", fontsize=7, color="#6b615b")


def ink_stroke(ax, points, shade, width, alpha=1.0, seed=0, dashed=False):
    if len(points) < 2:
        return
    points = rough_path(points, seed=seed)
    ax.plot(points[:, 0], points[:, 1], color="#1f1d1c" if shade == "black" else shade,
            linewidth=width + 0.6, alpha=alpha * 0.45, solid_capstyle="round", zorder=4)
    ax.plot(points[:, 0], points[:, 1], color=shade, linewidth=width, alpha=alpha,
            solid_capstyle="round", linestyle=(0, (3, 1.5)) if dashed else "solid", zorder=5)
    # A second imperfect pen trace creates a hand-inked rather than flat UI line.
    if width >= 2.2:
        second = rough_path(points, seed=seed + 1, amount=0.0007)
        ax.plot(second[:, 0], second[:, 1], color=shade, linewidth=0.45,
                alpha=alpha * 0.6, zorder=6)


def ink_labels(ax, case, structure, transform):
    graph = case.graphs[structure]
    candidates = []
    for class_id in MODEL_RLL_CLASSES:
        selected = graph["nodes"][graph["node_labels"] == class_id]
        if len(selected):
            point = normalized_path(selected.mean(axis=0)[None, :], case, transform)[0]
            candidates.append((point, f"{PREFIX[structure]}{model_segment_name(class_id)[1:]}"))
    candidates.sort(key=lambda item: item[0][1])
    for index, (point, text) in enumerate(candidates):
        y = 0.20 + index * 0.13
        ax.annotate(text, xy=point, xytext=(0.88, y), fontsize=9, color="#25211f",
                    fontweight="bold", ha="left", va="center",
                    arrowprops={"arrowstyle": "-", "color": "#4b433f", "linewidth": 0.65,
                                "connectionstyle": "arc3,rad=0.10"})
    preserved = []
    for class_id in MODEL_RML_CLASSES:
        selected = graph["nodes"][graph["node_labels"] == class_id]
        if len(selected):
            preserved.append(normalized_path(selected.mean(axis=0)[None, :], case, transform)[0])
    if preserved:
        ax.annotate(f"保留{PREFIX[structure]}4/5", xy=np.mean(preserved, axis=0), xytext=(0.03, 0.72),
                    fontsize=8.2, color="#403936", fontweight="bold",
                    arrowprops={"arrowstyle": "-", "color": "#514742", "linewidth": 0.75})


def ink_tree(ax, case, structure, transform, labels=True):
    ink_lung(ax)
    for current in ("artery", "vein", "airway"):
        paths, path_labels = load_paths(case, current)
        for index, (path, class_id) in enumerate(zip(paths, path_labels)):
            target = class_id in MODEL_RLL_CLASSES
            preserved = class_id in MODEL_RML_CLASSES
            root = class_id == MODEL_ROOT_CLASS
            if current != structure and not (target or preserved or root):
                continue
            points = normalized_path(path, case, transform)
            if current != structure:
                shade, width, alpha, dashed = "#77716b", 0.55, 0.12, False
            elif target:
                shade, width, alpha, dashed = "#27211f", 2.25, 0.94, False
            elif preserved:
                shade, width, alpha, dashed = "#665b55", 1.9, 0.92, True
            elif root:
                shade, width, alpha, dashed = "#49413d", 3.5, 0.66, False
            else:
                shade, width, alpha, dashed = "#746d67", 0.60, 0.13, False
            ink_stroke(ax, points, shade, width, alpha, seed=index + 17, dashed=dashed)
            if current == structure == "airway" and (target or preserved):
                points = smooth_path(points)
                for i in np.linspace(1, len(points) - 2, min(7, len(points) - 2), dtype=int):
                    tangent = points[i + 1] - points[i - 1]
                    norm = np.linalg.norm(tangent)
                    if norm > 1e-8:
                        normal = np.array([-tangent[1], tangent[0]]) / norm * 0.005
                        ax.plot([points[i, 0] - normal[0], points[i, 0] + normal[0]],
                                [points[i, 1] - normal[1], points[i, 1] + normal[1]],
                                color="#f7f4ee", linewidth=0.75, zorder=7)
    if labels:
        ink_labels(ax, case, structure, transform)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.02, 0.95, "R", fontsize=9, fontweight="bold", color="#332d29")
    ax.text(0.94, 0.95, "L", fontsize=9, fontweight="bold", color="#332d29")
    ax.text(0.49, 0.97, "S", fontsize=8, color="#332d29")
    ax.text(0.49, 0.02, "I", fontsize=8, color="#332d29")


def ink_instrument(ax, kind="forceps"):
    dark, mid, light = "#344149", "#7b898d", "#d9dfdf"
    if kind == "stapler":
        ax.add_patch(FancyBboxPatch((0.05, 0.07), 0.25, 0.055, boxstyle="round,pad=0.008",
                                   facecolor=mid, edgecolor=dark, linewidth=1.1, zorder=10))
        ax.add_patch(Polygon([[0.25, 0.12], [0.43, 0.24], [0.45, 0.22], [0.29, 0.09]],
                             closed=True, facecolor=light, edgecolor=dark, zorder=10))
        ax.add_patch(Polygon([[0.25, 0.07], [0.44, 0.18], [0.43, 0.20], [0.28, 0.11]],
                             closed=True, facecolor="#f1f2ef", edgecolor=dark, zorder=10))
        ax.add_patch(FancyBboxPatch((0.02, 0.025), 0.075, 0.09, boxstyle="round,pad=0.01",
                                   facecolor=mid, edgecolor=dark, zorder=10))
        for x in np.linspace(0.07, 0.25, 10):
            ax.plot([x, x + 0.025], [0.075, 0.12], color=dark, linewidth=0.35, alpha=0.6, zorder=11)
        ax.text(0.07, 0.16, "器械构图示意\n非击发位置", fontsize=6.8, color="#6c4f49", ha="center")
    elif kind == "scissors":
        ax.plot([0.06, 0.29], [0.06, 0.26], color=dark, linewidth=3.2, solid_capstyle="round")
        ax.plot([0.11, 0.30], [0.05, 0.21], color=mid, linewidth=2.4, solid_capstyle="round")
        ax.add_patch(Ellipse((0.055, 0.055), 0.065, 0.045, angle=35,
                             fill=False, edgecolor=dark, linewidth=1.5))
        ax.add_patch(Ellipse((0.13, 0.025), 0.065, 0.045, angle=35,
                             fill=False, edgecolor=dark, linewidth=1.5))
    else:
        ax.plot([0.05, 0.31], [0.06, 0.28], color=dark, linewidth=3.0, solid_capstyle="round")
        ax.plot([0.09, 0.31], [0.025, 0.25], color=mid, linewidth=2.1, solid_capstyle="round")
        ax.plot([0.29, 0.34], [0.26, 0.31], color=dark, linewidth=1.3)
        ax.plot([0.30, 0.35], [0.24, 0.28], color=dark, linewidth=1.3)
        for t in np.linspace(0.1, 0.8, 9):
            x, y = 0.05 + 0.26 * t, 0.06 + 0.22 * t
            ax.plot([x - 0.006, x + 0.006], [y - 0.005, y + 0.005],
                    color=light, linewidth=0.5)


def ink_nodes(ax, station):
    for x, y in [(0.19, 0.24), (0.24, 0.29), (0.20, 0.34)]:
        ax.add_patch(Ellipse((x, y), 0.045, 0.030, angle=20,
                             facecolor="#c8c1b9", edgecolor="#514944", linewidth=0.8, zorder=8))
    ax.annotate(f"No.{station}（示意，非本例分割）", xy=(0.22, 0.29), xytext=(0.03, 0.47),
                fontsize=7.2, color="#594d47",
                arrowprops={"arrowstyle": "-", "color": "#594d47", "linewidth": 0.65})
