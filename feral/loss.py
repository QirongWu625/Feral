"""Texture loss: does the output have the same statistics as crops of the exemplar?

Three families of features are compared by sliced Wasserstein distance (sort both sets of values along
random directions and compare the sorted lists):
  v  VGG-19 activations at four depths and two image scales,
  p  responses to random 5x5 pixel-patch filters at four scales,
  c  colour, at three levels of blur.
Only distributions are compared, never positions, so the output is free to be a new piece of the same texture.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VGG_URL = "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth"
CONVS = {0: (3, 64), 2: (64, 64), 5: (64, 128), 7: (128, 128), 10: (128, 256), 12: (256, 256),
         14: (256, 256), 16: (256, 256), 19: (256, 512)}
POOLS = (4, 9, 18)
TAPS = (0, 5, 10, 19)   # relu1_1, relu2_1, relu3_1, relu4_1
QUANTILES = 8192


class VGG(nn.Module):
    """The convolutional front of VGG-19 with average pooling. Weights are downloaded once into the
    torch hub cache (about 550 MB), or into weights_dir if given."""

    def __init__(self, weights_dir=None):
        super().__init__()
        sd = torch.hub.load_state_dict_from_url(VGG_URL, model_dir=weights_dir, map_location="cpu", progress=True)
        self.convs = nn.ModuleDict()
        for i, (a, b) in CONVS.items():
            c = nn.Conv2d(a, b, 3, padding=1)
            c.weight.data = sd[f"features.{i}.weight"]
            c.bias.data = sd[f"features.{i}.bias"]
            self.convs[str(i)] = c
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        out = []
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):
            x = (x - self.mean) / self.std
            for i in range(20):
                if i in POOLS:
                    x = F.avg_pool2d(x, 2)
                elif str(i) in self.convs:
                    x = F.relu(self.convs[str(i)](x))
                    if i in TAPS:
                        out.append(x.float())
        return out


class TextureLoss:
    def __init__(self, device, bank, weights=(1.0, 1.0, 3.0), weights_dir=None):
        """bank: (N, 3, H, W) exemplar crops in 0..1. weights: of the v, p and c families."""
        self.vgg = VGG(weights_dir).to(device).eval().to(memory_format=torch.channels_last)
        self.w = weights
        g = torch.Generator(device=device).manual_seed(0)
        self.kern = [torch.randn(24, 3, 5, 5, device=device, generator=g) for _ in range(4)]
        self.kern = [k / k.flatten(1).norm(dim=1).view(-1, 1, 1, 1) for k in self.kern]
        self.proj = {}
        self.target = {}
        with torch.no_grad():
            acc = {}
            for i in range(0, bank.shape[0], 4):
                for key, (f, _) in self.features(bank[i:i + 4]).items():
                    C = f.shape[1]
                    if key not in self.proj:
                        n = min(C, 64) if key[0] == "v" else min(C * 4, 24)
                        proj = torch.randn(n, C, device=device, generator=g)
                        proj = proj / proj.norm(dim=1, keepdim=True)
                        if key[0] == "c":
                            proj[:3] = torch.eye(3, device=device)
                        self.proj[key] = proj
                    f = f.permute(1, 0, 2, 3).reshape(C, -1)
                    if f.shape[1] > 16000:
                        f = f[:, torch.randint(0, f.shape[1], (16000,), device=device, generator=g)]
                    acc.setdefault(key, []).append(self.proj[key] @ f)
            for key, parts in acc.items():
                p = torch.cat(parts, 1).sort(dim=1).values
                idx = torch.linspace(0, p.shape[1] - 1, QUANTILES, device=device).round().long()
                self.target[key] = (p[:, idx], p.var(dim=1).mean() + 1e-8)

    def features(self, x):
        """name -> (feature map, weight)."""
        out = {}
        for lvl, xx in enumerate((x, F.avg_pool2d(x, 2))):
            for j, f in enumerate(self.vgg(xx.contiguous(memory_format=torch.channels_last))):
                out[f"v{lvl}{j}"] = (f, self.w[0] / (1 + lvl))
        for j, s in enumerate((1, 2, 4, 8)):
            out[f"p{j}"] = (F.conv2d(F.avg_pool2d(x, s) if s > 1 else x, self.kern[j]), self.w[1])
        for j, s in enumerate((1, 4, 16)):
            out[f"c{j}"] = (F.avg_pool2d(x, s) if s > 1 else x, self.w[2])
        return out

    def __call__(self, x):
        """Returns (loss, {family: unweighted sum}) for a batch of outputs x."""
        total = 0
        parts = {"v": 0.0, "p": 0.0, "c": 0.0}
        for key, (f, weight) in self.features(x).items():
            C = f.shape[1]
            f = f.permute(1, 0, 2, 3).reshape(C, -1)
            if f.shape[1] > 24000:
                f = f[:, torch.randint(0, f.shape[1], (24000,), device=f.device)]
            p = (self.proj[key] @ f).sort(dim=1).values
            t, var = self.target[key]
            t = F.interpolate(t[None], size=p.shape[1], mode="linear", align_corners=True)[0]
            l = ((p - t) ** 2).mean() / var
            total = total + weight * l
            parts[key[0]] += float(l.detach())
        return total, parts
