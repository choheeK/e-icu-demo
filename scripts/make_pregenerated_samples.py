"""
make_pregenerated_samples.py — 3강 노트북 09 폴백용 생성 샘플 (L3-SETUP-DATA.md §4)

노트북 09의 A1-2(T/betas) · A1-3(TinyUNet) · A1-4(학습) · A1-5(sample)와 '같은 코드'로
diffusion을 학습시켜 결과를 저장한다. 노트북을 고치면 이 스크립트도 같이 고칠 것.
로컬(Apple Silicon)에서는 MPS로 학습한다. Colab GPU 기준 EPOCHS=15, 여기서는 넉넉히 30.
"""
import os
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

torch.manual_seed(42)
np.random.seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"디바이스: {DEVICE}")

d = np.load(os.path.join(DATA, "medmnist_pneumonia.npz"))
Ximg = d["X"].astype("float32") / 255.0          # (N,28,28) 0~1 — 표시용
Xdif = Ximg * 2.0 - 1.0                           # ★ 학습은 -1~1. 노트북과 동일
print(f"학습 이미지 {Ximg.shape}")

# ── 노트북 09 A1-2 와 동일 ──────────────────────────────────
T = 300
betas = torch.linspace(1e-4, 0.02, T)
alphas_bar = torch.cumprod(1.0 - betas, dim=0)

# ── 노트북 09 A1-3 과 동일 ──────────────────────────────────
class TinyUNet(nn.Module):
    """28x28 흑백용 최소 U-Net. 시간 t 를 임베딩해 각 블록에 더한다."""
    def __init__(self, ch=64):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(1, ch), nn.SiLU(), nn.Linear(ch, ch))
        self.e1 = nn.Sequential(nn.Conv2d(1,  ch, 3, padding=1), nn.GroupNorm(8, ch), nn.SiLU())
        self.e2 = nn.Sequential(nn.Conv2d(ch, ch*2, 3, stride=2, padding=1), nn.GroupNorm(8, ch*2), nn.SiLU())
        self.mid= nn.Sequential(nn.Conv2d(ch*2, ch*2, 3, padding=1), nn.GroupNorm(8, ch*2), nn.SiLU())
        self.d1 = nn.Sequential(nn.ConvTranspose2d(ch*2, ch, 4, stride=2, padding=1), nn.GroupNorm(8, ch), nn.SiLU())
        self.out= nn.Conv2d(ch*2, 1, 3, padding=1)
    def forward(self, x, t):
        te = self.temb(t.float().unsqueeze(1) / 300.0)[:, :, None, None]
        h1 = self.e1(x) + te
        h2 = self.e2(h1)
        h2 = self.mid(h2)
        h  = self.d1(h2)
        return self.out(torch.cat([h, h1], dim=1))

# ── 노트북 09 A1-4 와 동일 (EPOCHS 만 30) ────────────────────
EPOCHS = 30
model = TinyUNet().to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=2e-4)
X = torch.tensor(Xdif).unsqueeze(1)
loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X), batch_size=128, shuffle=True)
ab = alphas_bar.to(DEVICE)

import time; t0 = time.time()
for ep in range(1, EPOCHS + 1):
    tot = 0
    for (xb,) in loader:
        xb = xb.to(DEVICE)
        t = torch.randint(0, T, (len(xb),), device=DEVICE)
        eps = torch.randn_like(xb)
        a = ab[t][:, None, None, None]
        xt = a.sqrt() * xb + (1 - a).sqrt() * eps
        loss = ((model(xt, t) - eps) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(xb)
    print(f"  epoch {ep:2d}/{EPOCHS}  loss {tot/len(X):.4f}", flush=True)
print(f"✅ 학습 완료 ({time.time()-t0:.0f}초)")

# ── 노트북 09 A1-5 와 동일 ──────────────────────────────────
@torch.no_grad()
def sample(model, n=32):
    x = torch.randn(n, 1, 28, 28, device=DEVICE)
    for t in reversed(range(T)):
        tt = torch.full((n,), t, device=DEVICE, dtype=torch.long)
        eps = model(x, tt)
        a, b = ab[t], betas[t].to(DEVICE)
        x = (x - b / (1 - a).sqrt() * eps) / (1 - b).sqrt()
        if t > 0:
            x = x + b.sqrt() * torch.randn_like(x)
    x = (x.clamp(-1, 1) + 1) / 2
    return x.squeeze(1).cpu().numpy()

samples = sample(model, 64)
print(f"생성 완료: {samples.shape}  범위 [{samples.min():.2f}, {samples.max():.2f}]")

out = os.path.join(DATA, "medmnist_pregenerated.npz")
np.savez_compressed(
    out,
    samples=samples.astype("float32"),
    real=Ximg[:64].astype("float32"),
    epochs=np.array(EPOCHS),
)
print(f"✅ 저장 완료  ({os.path.getsize(out)/1e6:.2f} MB)")

# 눈으로 확인할 격자 저장
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(8, 8, figsize=(8, 8))
for ax, img in zip(axes.ravel(), samples):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "check_generated.png"), dpi=120)
print("✅ scripts/check_generated.png 저장 — 눈으로 확인할 것")

# 다양성 간단 체크 (모드 붕괴 감지)
flat = samples.reshape(64, -1)
pairdist = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1)
off = pairdist[np.triu_indices(64, 1)]
print(f"샘플 간 평균 거리 {off.mean():.3f} (0에 가까우면 모드 붕괴)")
