import numpy as np
import torch
from PIL import Image

from experiments.soccernet_full_v2.compare_backbones import Letterboxed
from soccer_gif_reid.augment import CLIP_MEAN, CLIP_STD, preprocess
from soccer_gif_reid.common import read_rgb


def test_letterbox_matches_clip_preprocess_at_clip_size(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for index, size in enumerate([(40, 90), (300, 120), (64, 64)]):
        path = tmp_path / f"{index}.png"
        Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(path)
        rows.append({"path": str(path)})
    dataset = Letterboxed(rows, 224, CLIP_MEAN.flatten().tolist(), CLIP_STD.flatten().tolist())
    for index, row in enumerate(rows):
        assert torch.equal(dataset[index], preprocess(read_rgb(row["path"])))


def test_letterbox_uses_native_canvas_and_encoder_normalization(tmp_path):
    path = tmp_path / "tall.png"
    Image.new("RGB", (50, 200), (255, 255, 255)).save(path)
    x = Letterboxed([{"path": str(path)}], 448, [0.5] * 3, [0.5] * 3)[0]
    assert x.shape == (3, 448, 448)
    assert torch.allclose(x[:, 224, 224], torch.ones(3))  # White player pixels map to +1.
    pad = (torch.tensor([123, 117, 104]) / 255 - 0.5) / 0.5
    assert torch.allclose(x[:, 224, 0], pad)  # Side padding keeps the CLIP letterbox colour.
