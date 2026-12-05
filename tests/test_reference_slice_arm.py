import json

import tools.a_holdout_reference_slice_arm as module


def test_unique_name_scoring_preserves_raw_claim_but_rejects_coarse_name(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "volume").mkdir()
    data = {"slices": [{"anchor": "carina", "slice": 10, "llm": {"result": {
        "structures": [
            {"name": "trachea", "adjacent_to": ["esophagus"]},
            {"name": "left lung", "adjacent_to": ["trachea"]},
        ]
    }}}]}
    (tmp_path / "volume" / "case.json").write_text(json.dumps(data))
    level = module.prediction_levels_unique("case", "volume")["carina"]
    assert len(level["pairs"]) == 2
    assert level["pairs"][("esophagus", "trachea")] == {("esophagus", "trachea")}
    assert level["pairs"][("left lung", "trachea")] == set()
    assert "trachea" in level["structures"]


def test_cached_reference_levels_reconstruct_structures_and_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "reference").mkdir()
    data = {"slices": [{"anchor": "carina", "slice": 10,
                        "geometry_touching_pairs": [["trachea", "esophagus"]],
                        "geometry_nearest": {"trachea": {}, "aorta": {}}}]}
    (tmp_path / "reference" / "case.json").write_text(json.dumps(data))
    level = module.reference_levels_cached("case")["carina"]
    assert level["structures"] == {"trachea", "aorta", "esophagus"}
    assert level["pairs"] == {("esophagus", "trachea")}
