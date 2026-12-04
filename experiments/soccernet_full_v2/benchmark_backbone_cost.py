"""Time v8-style training steps and inference for CLIP ViT-L/14@224 and PE-Core-G/14@448.

Training steps use v8's paired microbatch-8 encode, Circle Loss and AdamW on 16 query and 16
reference images, with the head only and then the last two encoder blocks trainable. Inference
times the full embedding (encoder plus projection head) under bf16 autocast on random inputs,
including the video demo's 22 crops in chunks of 8. Run on an otherwise idle GPU.
"""
import json
import time

import torch
from pytorch_metric_learning.losses import CircleLoss
from torch import nn
from torch.nn import functional as F

from soccer_gif_reid.model import ProjectionModel, build_model
from soccer_gif_reid.train import cross_domain_circle

from .compare_backbones import BACKBONES
from .metadata import ROOT
from .train import paired_forward

DEV = torch.device("cuda:0")


class PEReID(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual.float()
        self.projection = ProjectionModel(input_dim=1280)
        self.unfrozen_blocks = 0
        self.set_trainable_blocks(0)

    def set_trainable_blocks(self, count):
        trunk = self.visual.trunk
        self.visual.requires_grad_(False)
        if count:
            for module in [*trunk.blocks[-count:], trunk.norm, trunk.attn_pool, trunk.head, self.visual.head]:
                module.requires_grad_(True)
        self.unfrozen_blocks = count

    def train(self, mode=True):
        super().train(mode)
        self.visual.eval()
        return self

    def encode_base(self, images):
        if self.unfrozen_blocks and self.training:
            return F.normalize(self.visual(images).float(), dim=-1)
        with torch.no_grad():
            return F.normalize(self.visual(images).float(), dim=-1)

    def forward(self, images):
        base = self.encode_base(images)
        with torch.autocast(device_type="cuda", enabled=False):
            return self.projection(base.float())


def pe_model():
    import open_clip
    from huggingface_hub import snapshot_download
    spec = BACKBONES["pe_core_g"]
    folder = snapshot_download(spec["repo"], revision=spec["revision"], ignore_patterns=["*.bin"])
    model = open_clip.create_model(f"local-dir:{folder}", require_pretrained=True)
    return PEReID(model.visual).to(DEV)


def timed(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def train_step_time(model, size, blocks):
    model.set_trainable_blocks(blocks)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-6)
    criterion = CircleLoss(m=.4, gamma=80)
    x = torch.randn(16, 3, size, size)
    y = torch.randn(16, 3, size, size)
    labels = torch.arange(16, device=DEV)

    def step():
        optimizer.zero_grad(set_to_none=True)
        xf, yf = paired_forward(model, x, y)  # v8's microbatch-8 encode, joint head.
        loss = cross_domain_circle(criterion, xf, yf, labels)
        loss.backward()
        optimizer.step()

    torch.cuda.reset_peak_memory_stats()
    seconds = timed(step, warmup=2, iters=8)
    model.set_trainable_blocks(0)
    return seconds, torch.cuda.max_memory_allocated() / 1e9, sum(p.numel() for p in params)


@torch.inference_mode()
def infer_time(model, size, batch, chunk=None):
    model.eval()
    x = torch.randn(batch, 3, size, size, device=DEV)

    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            parts = x.split(chunk) if chunk else [x]
            return torch.cat([model(part) for part in parts])

    return timed(run, warmup=3, iters=20)


def main():
    results = {}
    for name, make, size in (("clip_l14_224", lambda: build_model(DEV, ROOT / "weights"), 224),
                             ("pe_core_g14_448", pe_model, 448)):
        model = make()
        r = {"visual_params_B": sum(p.numel() for p in model.visual.parameters()) / 1e9}
        r["head_step_s"], r["head_step_peak_GB"], _ = train_step_time(model, size, 0)
        r["finetune_step_s"], r["finetune_step_peak_GB"], r["finetune_trainable_M"] = train_step_time(model, size, 2)
        r["finetune_trainable_M"] /= 1e6
        torch.cuda.reset_peak_memory_stats()
        for batch, chunk in ((1, None), (8, None), (22, 8), (22, None), (64, None)):
            r[f"infer_b{batch}{'_chunk' + str(chunk) if chunk else ''}_ms"] = 1000 * infer_time(model, size, batch, chunk)
        r["infer_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
        results[name] = r
        print(name, torch.cuda.get_device_name(DEV), json.dumps({k: round(v, 4) for k, v in r.items()}),
              flush=True)
        del model
        torch.cuda.empty_cache()
    a, b = results["clip_l14_224"], results["pe_core_g14_448"]
    print("ratios PE/CLIP", json.dumps({k: round(b[k] / a[k], 2) for k in a if k.endswith(("_s", "_ms"))}))


if __name__ == "__main__":
    main()
