"""Deterministically visualize one repaired tiny group and one real overflow group."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(results_path, output):
    results_path, output = Path(results_path), Path(output)
    records = json.loads(results_path.read_text())["records"]
    tiny = []
    overflow = []
    for row in records:
        global_max = np.asarray(row["global_occupancy"], dtype=float).max(1)
        own_max = np.asarray(row["own_sphere_occupancy"], dtype=float).max(1)
        for group, (before, after) in enumerate(zip(global_max, own_max)):
            if after > before:
                tiny.append((float(before), row["item_id"], group, float(after)))
        if len(row["group_faces"]) == 9:
            overflow.append((-int(row["group_faces"][-1]), row["item_id"], 8,
                             float(global_max[-1]), float(own_max[-1])))
    if not tiny or not overflow:
        raise ValueError("No repaired group or actual-overflow exemplar")
    # This is label-free: minimum original best-view occupancy, then ID, then group.
    _, tiny_id, tiny_group, tiny_own = sorted(tiny)[0]
    neg_faces, overflow_id, overflow_group, overflow_global, overflow_own = sorted(overflow)[0]
    selections = [("tiny repaired", tiny_id, tiny_group), ("maximum overflow", overflow_id, overflow_group)]
    size = 224; text_width = 330
    canvas = Image.new("RGB", (6 * size + text_width, 4 * size), "white")
    draw = ImageDraw.Draw(canvas)
    out_dir = results_path.parent
    metadata = []
    for block, (label, item, group) in enumerate(selections):
        with np.load(out_dir / f"{item}.npz", allow_pickle=False) as archive:
            before, after = archive["global_group_images"][group], archive["own_sphere_group_images"][group]
            before_mask, after_mask = archive["global_group_masks"][group], archive["own_sphere_group_masks"][group]
            faces = int(archive["group_face_counts"][group]); refs = int(archive["own_referenced_vertex_counts"][group])
        for row, views in enumerate((before, after)):
            y = (2 * block + row) * size
            for view, image in enumerate(views):
                canvas.paste(Image.fromarray(image), (view * size, y))
        before_best, after_best = float(before_mask.mean((1, 2)).max()), float(after_mask.mean((1, 2)).max())
        y = 2 * block * size
        draw.multiline_text((6 * size + 8, y + 8),
                            f"{label}\nitem {item}\ngroup {group}\nfaces {faces}\nreferenced vertices {refs}\n"
                            f"global best occupancy {before_best:.6f}\nown-sphere best occupancy {after_best:.6f}\n"
                            "top: global r02-exact\nbottom: own sphere", fill="black")
        metadata.append({"role": label, "item_id": item, "group_index": group, "faces": faces,
                         "referenced_vertices": refs, "global_best_occupancy": before_best,
                         "own_sphere_best_occupancy": after_best})
    canvas.save(output)
    selection_path = output.with_suffix(".json")
    selection_path.write_text(json.dumps({"selection": metadata, "selection_rule": {
        "tiny": "among groups whose own-sphere best-view occupancy strictly improves, minimum global best-view occupancy then item_id then group_index",
        "overflow": "actual top8 overflow only, maximum face count then item_id"},
        "source_results_sha256": sha(results_path), "montage_sha256": sha(output)}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--results", required=True); parser.add_argument("--output", required=True)
    args = parser.parse_args(); main(args.results, args.output)
