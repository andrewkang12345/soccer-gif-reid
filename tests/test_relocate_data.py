import json

from scripts.relocate_data import local_image_path, relocate_file


def test_local_image_path_handles_old_host_and_windows_paths(tmp_path):
    suffix = "data/soccernet_full_v2/queries/player/frame.png"
    expected = (tmp_path / suffix).as_posix()
    assert local_image_path(f"/mnt/data/project/{suffix}", tmp_path) == expected
    windows_path = "C:\\Users\\other\\project\\data\\soccernet_full_v2\\queries\\player\\frame.png"
    assert local_image_path(windows_path, tmp_path) == expected
    assert local_image_path(expected, tmp_path) == expected


def test_relocate_file_updates_images_but_preserves_provenance(tmp_path):
    data = tmp_path / "data/soccernet_full_v2"
    data.mkdir(parents=True)
    manifest = data / "manifest.jsonl"
    row = {
        "path": "/mnt/data/project/data/soccernet_full_v2/queries/one.png",
        "person_mask": "C:\\old\\data\\soccernet_full_v2\\masks\\one.png",
        "source_archive": "/mnt/data/project/data/soccernet_named_v1/archive.zip",
    }
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert relocate_file(manifest, tmp_path) == 2
    updated = json.loads(manifest.read_text(encoding="utf-8"))
    assert updated["path"] == (data / "queries/one.png").as_posix()
    assert updated["person_mask"] == (data / "masks/one.png").as_posix()
    assert updated["source_archive"] == row["source_archive"]
    assert relocate_file(manifest, tmp_path) == 0
