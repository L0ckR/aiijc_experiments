import tempfile
from pathlib import Path

import numpy as np

from src.quality_sample_weights import load_quality_loss_weights


def test_id_alignment_is_independent_of_csv_row_order():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "weights.csv"
        path.write_text("item_id,quality_loss_weight\nb,2.5\na,0.75\n")
        weights, provenance = load_quality_loss_weights(path, ["a", "b"])
        assert list(weights) == ["a", "b"]
        assert np.allclose(list(weights.values()), [.75, 2.5])
        assert provenance["train_rows"] == 2


def test_extra_held_ids_and_duplicate_rows_are_rejected():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "weights.csv"
        for contents in ("item_id,quality_loss_weight\na,1\nheld,1\n",
                         "item_id,quality_loss_weight\na,1\na,2\n",
                         "item_id,quality_loss_weight\na,nan\n",
                         "item_id,quality_loss_weight\na,-1\n"):
            path.write_text(contents)
            try:
                load_quality_loss_weights(path, ["a"])
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid sample weight table accepted")
