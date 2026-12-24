"""CPU inference dtype: bf16 where the hardware supports it, float32 otherwise, CUDA fp16.

    python tests/test_dtype.py

Regression: the engine hardcoded float32 on CPU, so a full SD 1.5 pipeline
(DreamShaper 8 + Hyper-SD) peaked near 5.5 GB and OOM-killed under a 6 GB limit,
while the same weights in bfloat16 peaked at 3.65 GB. The VAE stays float32 on CPU
(decode precision), with encode/decode wrappers casting across the dtype boundary.
No model is downloaded; the VAE is a fake that records the dtypes it sees.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from studio.engine import cpu_bf16_supported, pick_dtype, vae_fp32_on_cpu


class FakeVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 1)
        self.seen = {}

    def encode(self, x):
        self.seen["encode_in"] = x.dtype
        params = torch.cat([x, x], dim=1)  # mean + logvar, like AutoencoderKL
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(params))

    def decode(self, z, return_dict=True):
        self.seen["decode_in"] = z.dtype
        return (self.conv(z),)


def main():
    assert pick_dtype("cuda") == torch.float16
    assert pick_dtype("cuda", bf16_supported=True) == torch.float16, "CUDA path unchanged"
    assert pick_dtype("cpu", bf16_supported=True) == torch.bfloat16
    assert pick_dtype("cpu", bf16_supported=False) == torch.float32, "no hardware bf16: float32 fallback"
    assert isinstance(cpu_bf16_supported(), bool)

    vae = FakeVAE().to(torch.bfloat16)
    vae_fp32_on_cpu(vae)
    assert vae.conv.weight.dtype == torch.float32, "VAE weights stay float32"

    x = torch.randn(1, 4, 8, 8, dtype=torch.bfloat16)
    out = vae.encode(x)
    assert vae.seen["encode_in"] == torch.float32, "encode computes in float32"
    assert out.latent_dist.mean.dtype == torch.bfloat16, "latents come back in the UNet's dtype"
    assert out.latent_dist.sample().dtype == torch.bfloat16

    img = vae.decode(x, return_dict=False)[0]
    assert vae.seen["decode_in"] == torch.float32, "decode computes in float32"
    assert img.dtype == torch.float32

    print("test_dtype: all assertions passed")


if __name__ == "__main__":
    main()
