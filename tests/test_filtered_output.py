import json

import tools.a_holdout_filtered_output as module


def test_filter_changes_only_adjacent_to(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "volume").mkdir()
    data = {"slices": [{
        "anchor": "carina", "slice": 10,
        "geometry_touching_pairs": [["trachea", "esophagus"]],
        "llm": {"result": {"slice_summary": "unchanged", "structures": [{
            "name": "trachea",
            "adjacent_to": ["esophagus", "heart"],
            "spatial_note": "unchanged",
            "teaching_note": "unchanged",
        }]}},
    }]}
    (tmp_path / "volume" / "case.json").write_text(json.dumps(data))
    output = module.filter_case("case", "volume", "volume_filtered_2d")
    structure = output["slices"][0]["llm"]["result"]["structures"][0]
    assert structure["adjacent_to"] == ["esophagus"]
    assert structure["spatial_note"] == "unchanged"
    assert structure["teaching_note"] == "unchanged"
    assert output["slices"][0]["llm"]["result"]["slice_summary"] == "unchanged"
