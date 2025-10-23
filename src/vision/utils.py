
from pathlib import Path
import yaml

def save_yaml(obj: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True)

def yolo_data_yaml(root_images="data/images"):
    return {
        "path": root_images,
        "train": "train/images",
        "val": "val/images",
        "names": ["emergency_vehicle"]
    }
