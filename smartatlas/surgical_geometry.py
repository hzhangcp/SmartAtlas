"""Deterministic geometry helpers for patient-specific surgical atlas views."""

from __future__ import annotations

from collections import deque

import numpy as np

from smartatlas.surgical_ontology import MODEL_ROOT_CLASS


def undirected_edges(edge_index):
    """Deduplicate bidirectional graph edges while retaining prediction labels."""
    edge_index = np.asarray(edge_index, dtype=int)
    seen = set()
    indices = []
    for index, (start, end) in enumerate(edge_index.T):
        key = tuple(sorted((int(start), int(end))))
        if start == end or key in seen:
            continue
        seen.add(key)
        indices.append(index)
    return np.asarray(indices, dtype=int)


def resized_index_to_original(points, original_shape, resized_shape=(128, 128, 128)):
    """Invert the nearest-neighbour 128^3 display grid to source voxel indices."""
    points = np.asarray(points, dtype=float)
    scale = np.asarray(original_shape, dtype=float) / np.asarray(resized_shape, dtype=float)
    return (points + 0.5) * scale - 0.5


def _adjacency(n_nodes, edge_index):
    adjacency = [set() for _ in range(n_nodes)]
    for start, end in np.asarray(edge_index, dtype=int).T:
        if start != end:
            adjacency[int(start)].add(int(end))
            adjacency[int(end)].add(int(start))
    return adjacency


def proximal_anchor(nodes, edge_index, node_labels, target_class,
                    root_class=MODEL_ROOT_CLASS):
    """Select the target-labelled node nearest a central/root node by graph distance.

    Returns ``None`` when the target class is absent. A spatial fallback is used
    only for disconnected target components and is explicitly flagged; it must
    never be described as a verified branch origin.
    """
    nodes = np.asarray(nodes, dtype=float)
    node_labels = np.asarray(node_labels, dtype=int)
    target_nodes = np.flatnonzero(node_labels == target_class)
    if not len(target_nodes):
        return None
    root_nodes = np.flatnonzero(node_labels == root_class)
    if not len(root_nodes):
        # Keep the failure visible rather than inventing a central root.
        return {
            "node_index": None,
            "point_128": None,
            "status": "missing_predicted_root",
            "target_nodes": int(len(target_nodes)),
        }

    adjacency = _adjacency(len(nodes), edge_index)
    distances = np.full(len(nodes), -1, dtype=int)
    queue = deque()
    for root in root_nodes:
        distances[root] = 0
        queue.append(int(root))
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if distances[neighbor] < 0:
                distances[neighbor] = distances[current] + 1
                queue.append(neighbor)
    connected = distances[target_nodes] >= 0
    if connected.any():
        candidates = target_nodes[connected]
        minimum = distances[candidates].min()
        candidates = candidates[distances[candidates] == minimum]
        # Deterministic tie-break: closest spatially to the root centroid.
        root_center = nodes[root_nodes].mean(axis=0)
        selected = candidates[np.argmin(np.linalg.norm(nodes[candidates] - root_center, axis=1))]
        status = "graph_connected"
    else:
        root_center = nodes[root_nodes].mean(axis=0)
        selected = target_nodes[np.argmin(np.linalg.norm(nodes[target_nodes] - root_center, axis=1))]
        status = "disconnected_spatial_fallback"
    return {
        "node_index": int(selected),
        "point_128": nodes[selected].tolist(),
        "status": status,
        "graph_distance_edges": int(distances[selected]) if distances[selected] >= 0 else None,
        "target_nodes": int(len(target_nodes)),
        "root_nodes": int(len(root_nodes)),
    }


def class_label_centroid(nodes, node_labels, class_id):
    """Mean display coordinate for a class; ``None`` if no node is predicted."""
    selected = np.asarray(nodes)[np.asarray(node_labels) == class_id]
    return selected.mean(axis=0) if len(selected) else None
