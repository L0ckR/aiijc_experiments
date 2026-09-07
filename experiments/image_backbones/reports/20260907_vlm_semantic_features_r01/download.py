from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2-VL-2B-Instruct",revision="895c3a49bc3fa70a340399125c650a463535e71c",local_dir="data/pretrained/qwen2_vl_2b",allow_patterns=["*.json","*.txt","*.safetensors","README.md","LICENSE"],max_workers=3)
print("WEIGHTS_DOWNLOAD_COMPLETED",flush=True)
