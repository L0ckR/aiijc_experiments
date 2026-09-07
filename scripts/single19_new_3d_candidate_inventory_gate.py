"""Read-only local-pretrained inventory gate; no GPU, network, or training."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/single19_new_3d_candidate_inventory_gate"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError("immutable inventory gate already exists")
    entries = [
        ("DGCNN ModelNet40", "data/pretrained/dgcnn/model.cls.1024.t7", "already tested: pretrained transfer score recorded"),
        ("OpenShape PointBERT", "data/pretrained/openshape_no_lvis/model.pt", "already tested: frozen cache and compact full adaptation exist"),
        ("PointNeXt-S C64", "data/pretrained/pointnext_sm_c64/model.safetensors", "already strict-loaded and CPU reference-forwarded; native ops blocker recorded"),
        ("TRELLIS SparseStructureEncoder", "data/pretrained/trellis/ss_enc_conv3d_16l8_fp16.safetensors", "already strict-loaded; bounded CPU forward timed out at 600 seconds"),
        ("Aesthetic ViT linear head", "data/pretrained/aesthetic/sa_0_4_vit_l_14_linear.pth", "4KB 2D linear head, not a standalone 3D representation"),
    ]
    records = []
    for name, relative, disposition in entries:
        path = ROOT / relative
        records.append({"name": name, "path": relative, "bytes": path.stat().st_size,
                        "sha256": digest(path), "disposition": disposition})
    result = {
        "decision": "NO_GO_NO_UNTESTED_ELIGIBLE_LOCAL_PRETRAINED_3D_CANDIDATE",
        "selected_candidate": None,
        "scope": "read-only local inventory; no GPU, active-Colab mutation, network, checkpoint download, or training",
        "records": records,
        "reason": "Every locally available standalone 3D pretrained weight is either already experimentally covered or blocked by a documented native dependency/CPU gate. Reusing one under a new name would not be an independent candidate.",
        "next_action": "Do not create a new CPU smoke. Revisit only after a genuinely new locally licensed 3D checkpoint/repository is placed in scope, or after PointNeXt native dependency compatibility changes in a separately reviewed environment.",
        "evidence": ["reports/single19_3d_encoder_gate.md", "reports/single19_pointnext_readiness.md", "reports/single19_trellis_encoder_smoke/manifest.json", "reports/single19_individual_registry_audit.md"],
    }
    OUT.mkdir()
    (OUT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "README.md").write_text("# New local pretrained 3D candidate gate\n\n"
        "**NO_GO_NO_UNTESTED_ELIGIBLE_LOCAL_PRETRAINED_3D_CANDIDATE**. The complete local inventory contains no independent untested pretrained 3D representation. The five files and their exclusion evidence are in `manifest.json`. No smoke was run because that would duplicate a completed or blocked branch.\n")


if __name__ == "__main__":
    main()
