"""Download the registered public decoder checkpoint without authentication."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import urllib.request

RUN = Path(__file__).resolve().parent
CARD = json.loads((RUN / "experiment.json").read_text())
SPEC = CARD["provenance"]["checkpoint_download"]
DEST = Path(CARD["artifacts"]["planned_checkpoint"])
BASE = f"https://huggingface.co/{SPEC['repo']}/resolve/{SPEC['revision']}"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    if (RUN / "download_receipt.json").exists():
        raise FileExistsError("download receipt already exists")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        assert DEST.stat().st_size == SPEC["bytes"] and digest(DEST) == SPEC["sha256"]
        action = "reused_exact_existing"
    else:
        partial = DEST.with_suffix(".safetensors.part")
        with partial.open("xb") as output:
            with urllib.request.urlopen(BASE + "/" + SPEC["file"], timeout=45) as response:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        assert partial.stat().st_size == SPEC["bytes"] and digest(partial) == SPEC["sha256"]
        partial.rename(DEST)
        action = "downloaded_and_verified"
    metadata = RUN / "metadata"
    metadata.mkdir(exist_ok=True)
    urls = {
        "decoder_config.json": BASE + "/ckpts/ss_dec_conv3d_16l8_fp16.json",
        "model_card.md": BASE + "/README.md",
        "LICENSE": "https://raw.githubusercontent.com/microsoft/TRELLIS/442aa1e1afb9014e80681d3bf604e8d728a86ee7/LICENSE",
        "spatial.py": "https://raw.githubusercontent.com/microsoft/TRELLIS/442aa1e1afb9014e80681d3bf604e8d728a86ee7/trellis/modules/spatial.py",
    }
    receipts = {}
    for name, url in urls.items():
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read(2 * 1024 * 1024)
        (metadata / name).write_bytes(content)
        receipts[name] = {"url": url, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    with DEST.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(size))
    (metadata / "decoder_header.json").write_text(json.dumps(header, indent=2) + "\n")
    receipt = {"status": "completed", "time_utc": datetime.now(timezone.utc).isoformat(),
               "action": action, "checkpoint": str(DEST), "checkpoint_sha256": digest(DEST),
               "bytes": DEST.stat().st_size, "header_tensor_count": len([k for k in header if k != "__metadata__"]),
               "source_url": BASE + "/" + SPEC["file"], "metadata": receipts,
               "download_source_sha256": digest(Path(__file__)), "model_execution": False}
    (RUN / "download_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "action", "bytes", "header_tensor_count", "checkpoint_sha256")}))

if __name__ == "__main__":
    main()
