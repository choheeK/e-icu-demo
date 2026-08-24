"""
make_eicu_with_missing.py — 3강 노트북 08용 '결측 보존판' 생성 (L3-SETUP-DATA.md §2)

eicu_clean.csv 를 만든 prepare_data.py 파이프라인에서 '결측 대치' 단계만 뺀 판.
원본 PhysioNet 데이터 없이 repo의 eicu_raw.csv(병합만, 결측·이상치 그대로)에서 만든다.
prepare_data.py 의 process_clean() 과 같은 순서를 따르되:
  - 생리학적 범위 밖 값 -> NaN   (동일)
  - 범주형 원핫                  (동일)
  - 결측 플래그(_is_missing)     ★ 만들지 않음 — 노트북 08의 B-3에서 수강생이 직접 만든다.
                                   미리 넣으면 '중앙값' 기준선에 플래그가 포함돼
                                   플래그 유/무 비교 실습이 성립하지 않는다.
  - 중앙값 대치                  ★ 하지 않음 — NaN 그대로 남긴다

행 순서는 eicu_raw/eicu_clean 과 동일하게 유지한다 (10번 노트북의 정렬 assert 대응).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

# prepare_data.py 와 동일한 상수
CATEGORICAL_COLS = ["gender", "hospitaladmitsource"]
VALID_RANGES = {
    "heartrate_mean": (20, 250),
    "heartrate_min": (20, 250),
    "heartrate_max": (20, 300),
    "respiration_mean": (4, 60),
    "respiration_min": (4, 60),
    "sao2_mean": (50, 100),
    "sao2_min": (50, 100),
    "temperature_mean": (30, 43),
    "temperature_min": (30, 43),
    "temperature_max": (30, 43),
    "sbp_mean": (40, 300),
    "sbp_min": (40, 300),
    "sbp_max": (40, 300),
    "dbp_mean": (20, 200),
    "mbp_mean": (30, 220),
}

raw = pd.read_csv(os.path.join(DATA, "eicu_raw.csv"))
clean = pd.read_csv(os.path.join(DATA, "eicu_clean.csv"))
df = raw.copy()

# 1) 생리학적 범위 밖 값 -> NaN (prepare_data.py 와 동일)
for col, (lo, hi) in VALID_RANGES.items():
    if col in df.columns:
        n = int(((df[col] < lo) | (df[col] > hi)).sum())
        if n:
            print(f"  범위 밖 -> NaN: {col} {n}건")
        df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

# 2) 범주형 원핫 (prepare_data.py 와 동일)
df = pd.get_dummies(df, columns=[c for c in CATEGORICAL_COLS if c in df.columns],
                    dummy_na=False)
for c in df.columns:
    if df[c].dtype == bool:
        df[c] = df[c].astype(int)

# 3) 컬럼을 clean 과 같은 순서로 정렬 — 단, _is_missing 플래그는 제외
target_cols = [c for c in clean.columns if not c.endswith("_is_missing")]
missing_from_df = [c for c in target_cols if c not in df.columns]
assert not missing_from_df, f"clean에는 있는데 여기 없는 컬럼: {missing_from_df}"
df = df[target_cols]

# --- 검증 ---
assert len(df) == len(clean), "행 수 불일치"
assert (df["patientunitstayid"].values == clean["patientunitstayid"].values).all(), "행 순서 불일치"
assert df["hospital_expire_flag"].isna().sum() == 0, "타깃에 결측"
assert df["uniquepid"].isna().sum() == 0 and df["patientunitstayid"].isna().sum() == 0

r = df.isna().mean().sort_values(ascending=False)
r = r[r > 0]
print("\n결측이 있는 변수 (결측률):")
print((r * 100).round(1).to_string())
print(f"\n전체 결측 셀: {df.isna().sum().sum()}개 ({df.isna().mean().mean():.1%})")

# L3-SETUP-DATA.md §2 확인 기준
assert (r > 0).sum() >= 5, "결측 변수 5개 미만"
assert (r >= 0.20).sum() >= 2, "결측률 20% 이상 변수 2개 미만"
assert (r >= 0.90).sum() == 0, f"결측률 90% 이상 변수 존재: {r[r >= 0.90].index.tolist()}"

df.to_csv(os.path.join(DATA, "eicu_with_missing.csv"), index=False)
print(f"\n✅ data/eicu_with_missing.csv 저장 완료  {df.shape[0]}행 {df.shape[1]}열")
