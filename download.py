from pathlib import Path
from huggingface_hub import snapshot_download

revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
snapshot_download("Qwen/Qwen3-1.7B", revision=revision, local_dir="base")
Path("base/revision.txt").write_text(revision)
