"""The trained models of the four experiments and where their predictions are.

Each entry: dataset row label of the paper table, experiment id, model label,
prediction folder relative to the predictions root, and the metadata column that
splits one model's FOVs into separately reported test sets (cpg0039 only).
"""

from __future__ import annotations

from typing import NamedTuple

PREDICTIONS_ROOT = "/project/cell_paint_mono/predictions"


class Model(NamedTuple):
    dataset: str
    experiment: str
    label: str
    folder: str
    split_by: str | None = None
    in_paper: bool = True  # used in the paper tables (all models stay in the summary CSV)


DATASETS = {
    "cpg0000": "JUMP pilot (cpg0000)",
    "cpg0029": "Alternate dye pilot (cpg0029)",
    "cpg0036": "EU-OS bioactives (cpg0036)",
    "cpg0039": "Live Cell Painting (cpg0039)",
}

MODELS = [
    *[Model(DATASETS["cpg0000"], "cpg0000", f"{design} {cell_line}",
            f"cpg0000-jump-pilot/{design}/{cell_line}", in_paper=design == "gene_subset")
      for design in ("gene_subset", "random_wells") for cell_line in ("A549", "U2OS")],
    *[Model(DATASETS["cpg0029"], "cpg0029", dye_set, f"cpg0029-chroma-pilot/{dye_set}")
      for dye_set in ("standard_cp", "mitobrilliant", "phalloidin_400ls", "post_chromalive_cp", "chromalive")],
    *[Model(DATASETS["cpg0036"], "cpg0036", cell_line, f"cpg0036-EU-OS-bioactives/{cell_line}")
      for cell_line in ("HepG2", "U2OS")],
    Model(DATASETS["cpg0039"], "cpg0039", "Huh7", "cpg0039-garcia-fossa-livecellpainting/Huh7", "test_set"),
]
