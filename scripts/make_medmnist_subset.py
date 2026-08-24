"""
make_medmnist_subset.py — 3강 노트북 09용 PneumoniaMNIST 서브셋 (L3-SETUP-DATA.md §3)
"""
import os
import numpy as np
from medmnist import PneumoniaMNIST

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

rng = np.random.default_rng(42)

tr = PneumoniaMNIST(split="train", download=True)
te = PneumoniaMNIST(split="test", download=True)

Xtr, ytr = tr.imgs, tr.labels.squeeze()      # (N,28,28) uint8, (N,)
Xte, yte = te.imgs, te.labels.squeeze()
print(f"원본 train {Xtr.shape} test {Xte.shape}")

idx = rng.permutation(len(Xtr))[:3500]   # 4000이면 3.2MB로 3MB 기준 초과
Xtr, ytr = Xtr[idx], ytr[idx]

idx = rng.permutation(len(Xte))[:500]
Xte, yte = Xte[idx], yte[idx]

out = os.path.join(DATA, "medmnist_pneumonia.npz")
np.savez_compressed(
    out,
    X=Xtr.astype("uint8"), y=ytr.astype("int64"),
    X_test=Xte.astype("uint8"), y_test=yte.astype("int64"),
)
size_mb = os.path.getsize(out) / 1e6
print(f"✅ 저장 완료  train {Xtr.shape}  test {Xte.shape}  ({size_mb:.2f} MB)")
print(f"   폐렴 비율 train {ytr.mean():.1%}  test {yte.mean():.1%}")
assert Xtr.dtype == np.uint8 and Xtr.max() <= 255 and Xtr.max() > 100
assert size_mb < 3.0, "3MB 초과 — GitHub raw 로딩이 느려짐"
