from soccer_gif_reid import common


def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch):
    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(common.torch.backends.mps, "is_available", lambda: True)
    assert common.default_device() == "cuda:0"

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: False)
    assert common.default_device() == "mps"

    monkeypatch.setattr(common.torch.backends.mps, "is_available", lambda: False)
    assert common.default_device() == "cpu"
