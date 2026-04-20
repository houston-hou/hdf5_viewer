from __future__ import annotations

import json
from pathlib import Path


VIEWER_DIR = Path(__file__).resolve().parent
ROOT_DIR = VIEWER_DIR.parent
OUTPUT_PATH = VIEWER_DIR / "datasets.json"


def main() -> None:
    datasets = []
    for dataset_dir in sorted(path for path in ROOT_DIR.iterdir() if path.is_dir()):
        episodes = sorted(path.name for path in dataset_dir.glob("episode_*.hdf5"))
        if not episodes:
            continue
        datasets.append(
            {
                "id": dataset_dir.name,
                "name": dataset_dir.name,
                "label": dataset_dir.name,
                "root": dataset_dir.name,
                "displayFps": 30,
                "availableEpisodes": episodes,
            }
        )

    OUTPUT_PATH.write_text(json.dumps({"datasets": datasets}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {OUTPUT_PATH} with {len(datasets)} dataset(s).")


if __name__ == "__main__":
    main()
