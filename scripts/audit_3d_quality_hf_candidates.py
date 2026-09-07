"""Read-only public-weight and input-contract audit; no model inference or labels."""
import argparse
import hashlib
import importlib.util
import json
import urllib.parse
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    output = Path(config["output"])
    if (output / "results.json").exists():
        raise FileExistsError("Use a new run ID")
    results = []
    for spec in config["candidates"]:
        response = requests.get(
            "https://huggingface.co/api/models/" + spec["model_id"],
            params={"blobs": "true"}, timeout=40,
        )
        response.raise_for_status()
        metadata = response.json()
        if metadata["sha"] != spec["revision"]:
            raise ValueError("Upstream revision changed: " + spec["model_id"])
        files = metadata.get("siblings", [])
        tensors = [f for f in files if f["rfilename"].endswith(".safetensors")]
        results.append({
            "model_id": spec["model_id"], "revision": metadata["sha"],
            "created_at": metadata.get("createdAt"),
            "last_modified": metadata.get("lastModified"),
            "repository_creation_is_not_release_date": True,
            "gated": metadata.get("gated"),
            "license": metadata.get("cardData", {}).get("license"),
            "parameters": metadata.get("safetensors"),
            "weight_files": [{
                "name": f["rfilename"], "bytes": f.get("size"),
                "sha256": f.get("lfs", {}).get("sha256"),
            } for f in tensors],
            "intended_role": spec["role"],
        })
    selected = config["candidates"][0]
    upstream = output / "upstream_contract"
    upstream.mkdir(exist_ok=False)
    contract_hashes = {}
    for name in ("README.md", "config.json", "inference_example.py", "mesh2pc.py"):
        url = "https://huggingface.co/{}/resolve/{}/{}".format(
            selected["model_id"], selected["revision"], urllib.parse.quote(name),
        )
        response = requests.get(url, timeout=40)
        response.raise_for_status()
        (upstream / name).write_bytes(response.content)
        contract_hashes[name] = hashlib.sha256(response.content).hexdigest()
    dependencies = {}
    for name in ("torch", "spconv", "torch_scatter", "torch_sparse", "torch_cluster",
                 "flash_attn", "addict", "trimesh"):
        try:
            dependencies[name] = importlib.util.find_spec(name) is not None
        except (ImportError, ModuleNotFoundError):
            dependencies[name] = False
    result = {
        "status": "completed", "audit_only": True,
        "candidates": results, "selected_3d_model": selected["model_id"],
        "upstream_contract_sha256": contract_hashes,
        "local_dependency_presence": dependencies,
        "weights_downloaded": False, "inference_run": False,
        "labels_read": False, "challenge_score": None,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "limitation": "Public files and input contract verified; runtime and challenge transfer remain unmeasured.",
    }
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "selected": result["selected_3d_model"],
                      "models_checked": len(results), "inference_run": False}))


if __name__ == "__main__":
    main()
