from experiments.soccernet_full_v2.export_reid_coreml import coreml_checkpoint_kind


def test_coreml_export_accepts_supported_clip_checkpoint_formats():
    assert coreml_checkpoint_kind({"kind": "clip"}) == "clip"
    assert coreml_checkpoint_kind({
        "architecture": "GIF-CLIP-ViT-L14-Proj"
    }) == "GIF-CLIP-ViT-L14-Proj"
    assert coreml_checkpoint_kind({
        "architecture": "GIF-CLIP-ViT-B16-Proj"
    }) == "GIF-CLIP-ViT-B16-Proj"
    assert coreml_checkpoint_kind({"architecture": "unsupported"}) is None
