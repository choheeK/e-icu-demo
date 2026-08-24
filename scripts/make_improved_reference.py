"""
make_improved_reference.py — 3강 노트북 09·10용 강사 준비 개선본 (L3-SETUP-DATA.md §4-B)

07번(변수 선택) + 08번(결측 처리: 중앙값+is_missing 플래그)을 강사가 대표적으로 수행한
결과를 재현한다. 노트북 07·08 과 같은 절차(같은 시드·같은 분할·같은 모델)를 따른다.
행 순서는 eicu_clean.csv 와 동일하게 유지한다 (10번 노트북의 assert 가 검사).
"""
import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

SEED = 42
df = pd.read_csv(os.path.join(DATA, "eicu_with_missing.csv"))
ID_COLS = ["patientunitstayid", "uniquepid", "hospital_expire_flag"]
FEATURES = [c for c in df.columns if c not in ID_COLS]
y = df["hospital_expire_flag"]

# ── 08번: 중앙값 + is_missing 플래그 ─────────────────────
X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(df[FEATURES]),
                 columns=FEATURES, index=df.index)
for c in FEATURES:
    if df[c].isna().any():
        X[f"{c}_is_missing"] = df[c].isna().astype(int)
print(f"대치 후 변수 {X.shape[1]}개 (원래 {len(FEATURES)}개 + 플래그 {X.shape[1]-len(FEATURES)}개)")

# ── 07번: permutation importance 하위 제거 ────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr, va = next(gss.split(X, y, groups=df["uniquepid"]))

m = lgb.LGBMClassifier(random_state=SEED, class_weight="balanced", verbose=-1, n_jobs=1)
m.fit(X.iloc[tr], y.iloc[tr])
baseline = average_precision_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1])
print(f"전체 변수 기준선 AUPRC {baseline:.4f}")

perm = permutation_importance(m, X.iloc[va], y.iloc[va],
                              scoring="average_precision", n_repeats=10, random_state=SEED)
order = X.columns[np.argsort(-perm.importances_mean)].tolist()

best_k, best_s = None, -1
for k in range(len(order), 4, -2):
    mm = lgb.LGBMClassifier(random_state=SEED, class_weight="balanced", verbose=-1, n_jobs=1)
    mm.fit(X.iloc[tr][order[:k]], y.iloc[tr])
    s = average_precision_score(y.iloc[va], mm.predict_proba(X.iloc[va][order[:k]])[:, 1])
    if s > best_s:
        best_k, best_s = k, s
print(f"선택 변수 {best_k}개 / 전체 {len(order)}개,  AUPRC {best_s:.4f}")

selected = order[:best_k]

# ── 저장 — 행 순서를 원본과 똑같이 유지 ──────────────────
out = X[selected].copy()
for c in ID_COLS:
    out[c] = df[c].values
out.to_csv(os.path.join(DATA, "eicu_improved_reference.csv"), index=False)

with open(os.path.join(DATA, "eicu_improved_reference_meta.json"), "w") as f:
    json.dump({"features": selected, "n_selected": best_k, "n_total": len(order),
               "auprc": round(float(best_s), 4), "auprc_baseline": round(float(baseline), 4),
               "imputation": "중앙값+플래그"},
              f, ensure_ascii=False, indent=2)

# ── 검증 (SETUP §4-B 확인 기준) ──────────────────────────
clean = pd.read_csv(os.path.join(DATA, "eicu_clean.csv"))
imp = pd.read_csv(os.path.join(DATA, "eicu_improved_reference.csv"))
assert (clean["patientunitstayid"].values == imp["patientunitstayid"].values).all(), "행 순서 불일치"
assert imp.isna().sum().sum() == 0, "개선본에 결측 존재"
assert set(imp.columns) != set(clean.columns), "원본과 변수 구성이 같음 — 2×2가 무의미"
for c in ID_COLS:
    assert c in imp.columns
print(f"✅ 저장 완료  원본 {clean.shape[1]}열 / 개선 {imp.shape[1]}열, 행 순서 동일")
