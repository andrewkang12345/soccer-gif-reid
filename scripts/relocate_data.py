"""Point SoccerNet v2 manifest image paths at this checkout after extraction."""

import json
from pathlib import Path


DATA_SUFFIX = "/data/soccernet_full_v2/"
IMAGE_FIELDS = ("path", "person_mask", "shirt_mask", "shorts_mask")


def local_image_path(value, root):
    normalized = value.replace("\\", "/")
    start = normalized.lower().find(DATA_SUFFIX)
    if start < 0:
        return value
    relative = normalized[start + len(DATA_SUFFIX):]
    if ".." in Path(relative).parts:
        raise ValueError(f"Image path leaves the data directory: {value}")
    return (root / "data/soccernet_full_v2" / relative).as_posix()


def relocate_file(path, root):
    if not path.is_file():
        print("missing", path)
        return 0

    changed = 0
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            for field in IMAGE_FIELDS:
                value = row.get(field)
                if isinstance(value, str):
                    updated = local_image_path(value, root)
                    if updated != value:
                        row[field] = updated
                        changed += 1
            rows.append(row)

    if changed:
        with path.open("w", encoding="utf-8", newline="\n") as target:
            for row in rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(root)}: {changed} image paths updated")
    return changed


def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "data/soccernet_full_v2"
    manifest = data / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest}. See DATA.md")
    relocate_file(manifest, root)
    backup = data / "backup_prerepartition/masked_queries.jsonl"
    if backup.is_file():
        relocate_file(backup, root)


if __name__ == "__main__":
    main()
