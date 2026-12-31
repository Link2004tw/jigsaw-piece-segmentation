# jigsaw-piece-segmentation

**Live interactive demo:** [link2004tw.github.io/projects/jigsaw-piece-segmentation/](https://link2004tw.github.io/projects/jigsaw-piece-segmentation/) — a JS re-implementation of the pipeline: Canny → candidate grid → density test → piece crops.

Classical computer vision — no machine learning — for segmenting scattered
jigsaw pieces from an image: detect the puzzle's grid size, size the pieces
from the frequency spectrum, validate candidate grid lines by edge density,
and cut every piece out (color crop + edge-map crop) ready for matching.

Milestone 1 of a university team project (the 5-person task split and
validation criteria are in
[DOCS/milestone1-tasks.md](DOCS/milestone1-tasks.md)). The piece-matching /
assembly stage (Milestone 2) is not part of this repository.

## The pieces

Square-based jigsaw pieces with interlocking tabs, in 2×2, 4×4 and 8×8
grids, on 224×224 images. The project's dataset was 110 images per grid
size plus 110 solved reference images — cartoon stills, **not redistributed
here** (copyright). See [Dataset](#dataset) for the expected layout.

## How it works — no ML

| File | What it does |
|---|---|
| `main.py` | Preprocessing toolkit + interactive demo — bilateral filtering (edge-preserving denoise), CLAHE contrast enhancement, unsharp masking, Canny-based edge boosting. See [DOCS/noise-reduction.md](DOCS/noise-reduction.md) for why these filters |
| `src/grid_size_detection.py` | Grid size (2/4/8) three ways — Hough-line grid detection, contour counting, connected components — combined by majority vote |
| `src/grid_edge_scoring.py` | Grid size by scoring edge density along candidate grid lines for each n |
| `src/segmentation_grid.py` | Validated-grid segmentation: Canny edges ANDed with a candidate grid mask at the finest piece size (8×8), then each candidate line kept only if ≥50% of its pixels carry edges — the surviving lines are the true grid, whatever the puzzle's actual size |
| `src/segmentation_uniform.py` | FFT piece-size detection (dominant spectral peaks = tile spacing) plus uniform-grid segmentation for the known 2×2/4×4/8×8 layouts |

The core trick (in `src/segmentation_grid.py` and, step by step, in
[segmentation_exploration.ipynb](notebooks/segmentation_exploration.ipynb)):
piece boundaries are *geometry*, picture content is not. Instead of a
learned model, the pipeline:

1. Grayscale, then invert-pad the 1-px border so the outer frame reads as
   an edge.
2. Canny edges.
3. Build a grid mask at the **smallest possible piece size** (8×8 → lines
   every 28 px) and AND it with the edges — only edges lying on a candidate
   line survive.
4. Close small gaps morphologically (1×5 and 5×1 kernels).
5. Measure edge density along each candidate line and keep the lines at
   ≥50% — a real piece boundary lights up almost fully, a picture edge that
   merely crosses the line does not.
6. Cut the image along the surviving lines; save each piece twice — the
   color crop and its edge-map crop.

The FFT variant (`src/segmentation_uniform.py`,
[fft_piece_size.ipynb](notebooks/fft_piece_size.ipynb)) sizes the pieces
without any grid assumption: periodic tile spacing shows up as peaks in the
row/column sums of the magnitude spectrum.

## Dataset

Not included. The scripts expect:

```
data/raw/Gravity_Falls/puzzle_2x2/*.jpg   # scattered pieces, 2×2 puzzles
data/raw/Gravity_Falls/puzzle_4x4/*.jpg
data/raw/Gravity_Falls/puzzle_8x8/*.jpg
data/raw/Gravity_Falls/correct/*.png      # solved reference images
```

Put your own images there (or adjust the path constants at the top of each
script). Outputs are written to `data/processed/...` (git-ignored).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # opencv-python, numpy, matplotlib

python main.py        # interactive single-image preprocessing demo
```

The notebooks run top-to-bottom with a dataset in place; their outputs are
cleared in this repo.

## Repository history

This is a cleaned public rebirth of a private university repository:

- The 440-image dataset was removed (copyright) — code and docs only.
- Committed, unresolved merge conflicts in the segmentation script were
  resolved (the Canny-based, 1-px-line side, which matches the documented
  pipeline); a stray conflict marker at the end of the uniform segmentation
  script was removed.
- Byte-identical duplicates, empty stubs and a superseded first FFT
  experiment were dropped; files were renamed to descriptive names
  (`preprocessing.py` → `grid_size_detection.py`, `preprocessingv2.py` →
  `grid_edge_scoring.py`, `segmentation.py` → `segmentation_grid.py`,
  `segmentationv2.py` → `segmentation_uniform.py`).
- Unused dependencies (scipy, scikit-image, json5) were removed — nothing
  imports them.
- Notebook outputs were cleared and the docs reframed as standalone pages.

Known limitations, kept honest: `src/segmentation_grid.py` hardcodes the
8×8 candidate mask and 224-px image height (`grid_edges[1:225, ...]`); the
scripts are exploration-style module-level code, not a packaged library.

## Docs

- [DOCS/milestone1-tasks.md](DOCS/milestone1-tasks.md) — the 5-person task
  split and the validation criteria (exactly 4/16/64 contours, no merging,
  no fragmentation)
- [DOCS/noise-reduction.md](DOCS/noise-reduction.md) — why bilateral
  filtering and adaptive thresholding fit cartoon-like images
- [DOCS/pipeline.md](DOCS/pipeline.md) — the full Milestone-1 flowchart
