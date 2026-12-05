# SmartAtlas — Code and Evaluation Repository

Public repository: https://github.com/hzhangcp/SmartAtlas

SmartAtlas is a geometry-grounded pipeline for patient-specific chest CT teaching-slice generation and adjacency auditing. TotalSegmentator provides localization masks, deterministic rules derive geometric facts, and an LLM optionally narrates those facts. Adjacency claims are checked post hoc; violations are flagged rather than removed.

This repository accompanies **“SmartAtlas: Geometry-Grounded Generation and Adjacency Auditing of Patient-Specific Chest CT Teaching Slices.”** The supported claims concern model-reference consistency, backend coverage, and computational feasibility, not human-verified anatomy or teaching effectiveness.

## Included material

- Core source code in `smartatlas/`, analysis scripts in `tools/`, and tests in `tests/`.
- Full per-case JSON caches for the development arms in `data/mvp_batch/` and all frozen 50-patient holdout arms in `data/holdout_a/`.
- Raw outputs for the shared-reference-slice, matched-template, unique-name, and geometry-ablation controls.
- A row-level patient × proxy manifest, per-patient counts, scoring scripts, and aggregate result JSON files.
- Public-video sampling and audit records, without redistributing the videos.
- Environment pins in `requirements.txt` and SHA256 file hashes in `MANIFEST.sha256`.

No API keys, author identities, raw CT volumes, segmentation NIfTI files, or raw patient videos are included. Public case identifiers are retained for reproducibility.

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The optional free-text direction audit additionally uses the parsing environment described in `REPRODUCE.md`; it is not required for the core tests.

## Public data

Download data from the original sources rather than redistributing them here.

| Dataset | Source | Expected local layout |
|---|---|---|
| RadGenome-Chest CT / CT-RATE | https://huggingface.co/datasets/RadGenome/RadGenome-ChestCT | `data/RadGenome/dataset/` |
| TotalSegmentator CT dataset, v2.0.1 | https://doi.org/10.5281/zenodo.10047292 | `data/TotalSegmentator/<case>/` |
| Public CT-derived nodule videos | https://data.mendeley.com/datasets/h7b4ryrbzw/1 | Original videos remain external |

RadGenome identity affines require restoring 3-mm z-spacing before TotalSegmentator inference. The frozen holdout contains 50 patients, one volume each, with no patient overlap with development.

The source record lists 848 nodule videos (PRE 333, MIA 376, IAC 139), whereas the local archive contained 836 (321/376/139); all 12 missing files were PRE. The evaluated videos are fixed CT-derived exports, not unconstrained screen recordings.

## Current principal results

All relation metrics below are displayed-slice 2D consistency with SAT-generated reference masks, not expert-confirmed anatomical accuracy. Bootstrap intervals resample patients.

| Frozen 50-patient arm | Precision | Recall | F1 |
|---|---:|---:|---:|
| SmartAtlas, TS-selected proxy | 51.10% | 34.80% | 41.41% |
| Gemini E5, reference slice | 25.24% | 18.86% | 21.59% |
| Original actual-TS template | 54.97% | 32.93% | 41.19% |

After merged-proxy reconciliation, 249 reference and 250 TS patient × proxy positions are present, with 249 shared and one TS-only position. Per-level and exact/mismatched-z target counts both sum to 2,402. All-claim precision is 50.85%, 20.88%, and 54.70% for volume, E5, and template, respectively.

The exact Gemini convention-corrected count is 1,182/1,740 = 67.93% in-mask among matched points and 42.14% among all 2,805 emitted points. The patient-cluster 95% CI is 65.01%–70.59%. Counts are computed directly from per-point rows, not inferred from rounded rates.

### Post-freeze shared-reference controls

| Arm | Precision | Recall | F1 |
|---|---:|---:|---:|
| Shared-reference SmartAtlas | 58.38% | 37.84% | 45.92% |
| Matched shared-reference template | 66.28% | 36.01% | 46.67% |
| Shared contours/names/centroids, no geometric facts | 25.33% | 25.02% | 25.17% |

Shared SmartAtlas minus E5 F1 is +24.33 percentage points [22.45, 26.31]. Shared LLM minus matched-template F1 is −0.75 points [−1.48, −0.03]. Full geometric facts minus the ablated arm yield +20.75 F1 points [19.01, 22.46]. Thus the measured gain is explained primarily by segmentation and deterministic geometry, not by an LLM-specific improvement.

Post-audit filtering removes only structured `adjacent_to` entries that fail the displayed-slice 2D check. Original-volume precision/recall/F1 become 55.27%/32.76%/41.14%; shared-reference values become 66.30%/35.55%/46.29%. Paired F1 changes are −0.27 [−0.87, +0.31] and +0.37 [−0.26, +0.98] points, respectively. Narrative fields remain unchanged.

### Audit findings

- Whole-volume 3D verification passes 153 claims that fail on the actual displayed slice: 9.70% of 3D-passing claims [8.43, 11.09].
- Rule-detectable free-text/TS direction inconsistencies affect 18.58% of verifiable claims in the original volume arm and 13.35% in the shared-reference arm. These are not complete free-text error rates.
- The random public-video series produced 21/99 programmatically complete and proxy-ordered outputs. This is a feasibility result, not anatomical success.

## Offline reproduction

Run from the repository root with `PYTHONPATH=.`. These controls use included JSON caches and do not call paid APIs:

```bash
python tools/a_holdout_reference_slice_arm.py --phase evaluate
python tools/a_holdout_reference_slice_template.py
python tools/a_holdout_unique_name_sensitivity.py
python tools/a_holdout_geometry_ablation.py --phase evaluate
python tools/a_holdout_filtered_output.py
```

All five commands were executed successfully from the packaged release directory using only the included JSON caches. See `REPRODUCTION_CHECK.json` for the acceptance record.

The merged-anchor reconciliation (`tools/a_holdout_anchor_reconcile.py`) additionally reads public RadGenome masks. Displayed-slice and free-text audits read TS-generated masks, which can be regenerated from the public CT data. No hosted-model regeneration is needed to inspect the included outputs.

See `REPRODUCE.md` for the figure/table map, historical analyses, and the independent-holdout pipeline.

## Tests

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests/ -q
```

The free-text grammar tests use the optional parsing environment described in `REPRODUCE.md`. The release was checked with 19 core tests plus 5 additional grammar/ablation tests.

## API keys

Only regeneration of hosted-model outputs requires credentials:

```bash
export OPENAI_API_KEY=...
export DASHSCOPE_API_KEY=...
export GOOGLE_API_KEY=...
```

No credentials are included in this repository.
