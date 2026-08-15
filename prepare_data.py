"""
prepare_data.py — 의료 머신러닝 통합 실습용 데이터 생성 스크립트

eICU Collaborative Research Database Demo v2.0.1 (PhysioNet, ODbL v1.0) 원본에서
실습용 파생 데이터셋 5개를 재현 가능하게 생성한다.

생성물 (data/):
  eicu_raw.csv      병합만. 결측·이상치 그대로 (Block 0, 1용)
  eicu_clean.csv    전처리 완료 정답본 (Block 2, 3용)
  eicu_seq.npz      LSTM용 3차원 배열 (stay, time, feature)
  eicu_holdout.csv  리더보드 채점용. 정답 컬럼 제거
  _scoring_key.csv  홀드아웃 정답 (강사 전용)

실행: python prepare_data.py --raw-dir <원본디렉토리> --out-dir ./data
원본디렉토리 미지정 시 raw/ 아래에서 자동 탐색한다.
"""
from __future__ import annotations
import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd

RANDOM_STATE = 42
FIRST_HOURS = 24
FIRST_MINUTES = FIRST_HOURS * 60  # 입실 후 첫 24시간 = 1440분

# ----------------------------------------------------------------------------
# 특징 정의
# ----------------------------------------------------------------------------
# 활력징후는 소스 테이블이 나뉘어 있어 각각에서 가져와 요약한다.
#  - vitalPeriodic: 연속 모니터링 (heartrate, respiration, sao2) — 잘 채워짐
#  - vitalAperiodic: 비침습 혈압 (noninvasive*) — 잘 채워짐 (침습 systemic*는 15%뿐이라 제외)
#  - nurseCharting: 체온 — vitalPeriodic엔 6%뿐이라 nurseCharting에서 가져옴 (90%)
VITAL_PERIODIC_COLS = ["heartrate", "respiration", "sao2"]
APERIODIC_MAP = {
    "noninvasivesystolic": "sbp",
    "noninvasivediastolic": "dbp",
    "noninvasivemean": "mbp",
}
# 최종 활력징후 base 이름 (요약 통계 생성 대상)
VITAL_BASES = ["heartrate", "respiration", "sao2", "sbp", "dbp", "mbp", "temperature"]
VITAL_STATS = ["mean", "min", "max", "std"]

# LSTM 시퀀스에 쓸 활력징후 (24 x 5) — 모두 잘 채워진 것만
SEQ_VITALS = ["heartrate", "respiration", "sao2", "sbp", "mbp"]

# 검사 수치: eICU labname -> 실습용 컬럼명 (첫 24시간의 첫 측정값)
LAB_MAP = {
    "lactate": "lactate",
    "creatinine": "creatinine",
    "glucose": "glucose",
    "pH": "ph",
    "BUN": "bun",
    "sodium": "sodium",
    "potassium": "potassium",
    "bicarbonate": "bicarbonate",
    "WBC x 1000": "wbc",
    "platelets x 1000": "platelets",
    "Hgb": "hemoglobin",
    "Hct": "hematocrit",
    "albumin": "albumin",
    "total bilirubin": "bilirubin",
    "calcium": "calcium",
    "chloride": "chloride",
    "anion gap": "anion_gap",
}

# 결측 플래그를 만들 컬럼 (강사가 고정). 임상적으로 "의심될 때만 처방"되는 검사들.
# → 실제 결측률: lactate 81%, pH 76%, bilirubin 62%, albumin 58%, anion_gap 35%
MISSING_FLAG_COLS = ["lactate", "ph", "bilirubin", "albumin", "anion_gap"]

# 범주형 (원본 그대로 raw에 유지, clean에서 원핫)
CATEGORICAL_COLS = ["gender", "hospitaladmitsource"]

# 생리학적으로 가능한 범위 (임상 지식 기반). 벗어나면 센서 오류로 간주.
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

ID_COLS = ["patientunitstayid", "uniquepid"]
LABEL_COL = "hospital_expire_flag"


def log(msg: str) -> None:
    print(msg, flush=True)


def find_raw_dir(explicit: str | None) -> str:
    if explicit:
        if not os.path.isdir(explicit):
            sys.exit(f"[에러] 지정한 원본 디렉토리가 없습니다: {explicit}")
        return explicit
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    for pat in ["raw/**/patient.csv*", "../raw/**/patient.csv*", "**/patient.csv*"]:
        candidates += glob.glob(os.path.join(here, pat), recursive=True)
    if not candidates:
        sys.exit("[에러] patient.csv(.gz)를 raw/ 아래에서 찾지 못했습니다. --raw-dir로 지정하세요.")
    d = os.path.dirname(sorted(candidates)[0])
    log(f"[탐색] 원본 디렉토리: {d}")
    return d


def read_table(raw_dir: str, name: str, usecols=None) -> pd.DataFrame:
    hits = glob.glob(os.path.join(raw_dir, f"{name}.csv*"))
    if not hits:
        sys.exit(f"[에러] {name}.csv(.gz)를 찾지 못했습니다: {raw_dir}")
    path = hits[0]
    log(f"[로드] {os.path.basename(path)}")
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    return df


def require_cols(df: pd.DataFrame, cols, table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        sys.exit(
            f"[에러] {table} 테이블에 예상 컬럼이 없습니다: {missing}\n"
            f"       실제 컬럼: {list(df.columns)}"
        )


def parse_age(series: pd.Series) -> pd.Series:
    """'> 89' -> 90, 빈칸/비수치 -> NaN, 그 외 -> float."""
    def _one(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip()
        if s == "":
            return np.nan
        if ">" in s:  # '> 89'
            return 90.0
        try:
            return float(s)
        except ValueError:
            return np.nan
    return series.map(_one)


# ----------------------------------------------------------------------------
# 1. 병합 — stay 1개당 1행
# ----------------------------------------------------------------------------
def build_merged(raw_dir: str) -> pd.DataFrame:
    log("\n=== Step 1. 병합 ===")

    # --- patient: 기본 정보 + 라벨 ---
    patient = read_table(raw_dir, "patient")
    require_cols(
        patient,
        ["patientunitstayid", "uniquepid", "age", "gender",
         "admissionweight", "hospitaladmitsource", "hospitaldischargestatus"],
        "patient",
    )
    log(f"  patient 원본 행 수: {len(patient)}")

    p = patient[
        ["patientunitstayid", "uniquepid", "age", "gender",
         "admissionweight", "hospitaladmitsource", "hospitaldischargestatus"]
    ].copy()
    p["age"] = parse_age(p["age"])

    # 라벨: Expired -> 1, Alive -> 0, 그 외 -> NaN(제외)
    log("  라벨 변환 전 hospitaldischargestatus 분포:")
    log("    " + p["hospitaldischargestatus"].value_counts(dropna=False).to_string().replace("\n", "\n    "))
    status_map = {"Expired": 1, "Alive": 0}
    p[LABEL_COL] = p["hospitaldischargestatus"].map(status_map)
    before = len(p)
    p = p[p[LABEL_COL].notna()].copy()
    p[LABEL_COL] = p[LABEL_COL].astype(int)
    log(f"  라벨 결측 제거: {before} -> {len(p)} 행")
    log(f"  라벨 변환 후 분포: 사망 {int(p[LABEL_COL].sum())} / 생존 {int((p[LABEL_COL]==0).sum())} "
        f"(사망률 {p[LABEL_COL].mean():.1%})")
    p = p.drop(columns=["hospitaldischargestatus"])

    stay_ids = set(p["patientunitstayid"])

    def summarize(df, offset_col, value_cols, source):
        """첫 24시간 내 value_cols를 stay별 mean/min/max/std로 요약."""
        d = df[
            df["patientunitstayid"].isin(stay_ids)
            & (df[offset_col] >= 0)
            & (df[offset_col] <= FIRST_MINUTES)
        ]
        log(f"  [{source}] 첫 {FIRST_HOURS}시간 필터 후: {len(d)} 행")
        g = d.groupby("patientunitstayid")[value_cols].agg(VITAL_STATS)
        g.columns = [f"{c}_{s}" for c, s in g.columns]
        return g.reset_index()

    # --- vitalPeriodic: heartrate, respiration, sao2 ---
    vp = read_table(
        raw_dir, "vitalPeriodic",
        usecols=["patientunitstayid", "observationoffset"] + VITAL_PERIODIC_COLS,
    )
    log(f"  vitalPeriodic 원본 행 수: {len(vp)}")
    summ_vp = summarize(vp, "observationoffset", VITAL_PERIODIC_COLS, "vitalPeriodic")

    # --- vitalAperiodic: 비침습 혈압 -> sbp/dbp/mbp ---
    va = read_table(
        raw_dir, "vitalAperiodic",
        usecols=["patientunitstayid", "observationoffset"] + list(APERIODIC_MAP.keys()),
    )
    va = va.rename(columns=APERIODIC_MAP)
    log(f"  vitalAperiodic 원본 행 수: {len(va)}")
    summ_va = summarize(va, "observationoffset", list(APERIODIC_MAP.values()), "vitalAperiodic")

    # --- nurseCharting: 체온 (Temperature (C)) ---
    nc = read_table(
        raw_dir, "nurseCharting",
        usecols=["patientunitstayid", "nursingchartoffset",
                 "nursingchartcelltypevalname", "nursingchartvalue"],
    )
    log(f"  nurseCharting 원본 행 수: {len(nc)}")
    temp = nc[nc["nursingchartcelltypevalname"] == "Temperature (C)"].copy()
    temp["temperature"] = pd.to_numeric(temp["nursingchartvalue"], errors="coerce")
    temp = temp.dropna(subset=["temperature"])
    summ_temp = summarize(temp, "nursingchartoffset", ["temperature"], "nurseCharting(temp)")

    # --- 활력징후 병합 ---
    vital_summ = summ_vp.merge(summ_va, on="patientunitstayid", how="outer")
    vital_summ = vital_summ.merge(summ_temp, on="patientunitstayid", how="outer")
    log(f"  활력징후 요약 통합: {vital_summ.shape[1]-1}개 컬럼, {len(vital_summ)} stays")

    # --- lab: 첫 24시간의 첫 측정값 ---
    lab = read_table(
        raw_dir, "lab",
        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
    )
    log(f"  lab 원본 행 수: {len(lab)}")
    lab = lab[
        lab["patientunitstayid"].isin(stay_ids)
        & lab["labname"].isin(LAB_MAP.keys())
        & (lab["labresultoffset"] >= 0)
        & (lab["labresultoffset"] <= FIRST_MINUTES)
    ].copy()
    lab["labresult"] = pd.to_numeric(lab["labresult"], errors="coerce")
    lab = lab.dropna(subset=["labresult"])
    lab = lab.sort_values("labresultoffset")
    first_lab = lab.groupby(["patientunitstayid", "labname"])["labresult"].first().unstack()
    first_lab = first_lab.rename(columns=LAB_MAP)
    # 매핑에 있으나 데이터에 없는 검사는 NaN 컬럼으로 보장
    for target in LAB_MAP.values():
        if target not in first_lab.columns:
            first_lab[target] = np.nan
    first_lab = first_lab[list(dict.fromkeys(LAB_MAP.values()))].reset_index()
    log(f"  검사 수치: {first_lab.shape[1]-1}개 컬럼, {len(first_lab)} stays")

    # --- 병합 (left join: patient 기준) ---
    merged = p.merge(vital_summ, on="patientunitstayid", how="left")
    merged = merged.merge(first_lab, on="patientunitstayid", how="left")
    log(f"  최종 병합: {merged.shape[0]} 행 x {merged.shape[1]} 열")
    return merged


# ----------------------------------------------------------------------------
# 2. 전처리 (clean) — Block 1 스펙과 일치
# ----------------------------------------------------------------------------
def get_feature_numeric_cols(df: pd.DataFrame) -> list[str]:
    exclude = set(ID_COLS + [LABEL_COL] + CATEGORICAL_COLS)
    exclude |= {c for c in df.columns if c.endswith("_is_missing")}
    return [c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def process_clean(df_raw: pd.DataFrame, fit: dict | None = None):
    """raw -> clean. fit=None이면 train으로 파라미터를 학습, dict이면 그 파라미터 재사용(holdout)."""
    df = df_raw.copy()
    learning = fit is None
    if learning:
        fit = {}

    # 1) 결측 플래그 (채우기 전에!)
    for col in MISSING_FLAG_COLS:
        if col in df.columns:
            df[f"{col}_is_missing"] = df[col].isnull().astype(int)

    # 2) 생리학적 범위 밖 값 -> NaN
    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    # 3) 수치형 중앙값 대치 (train 중앙값 사용 → 누수 방지)
    num_cols = get_feature_numeric_cols(df)
    if learning:
        fit["medians"] = {c: df[c].median() for c in num_cols}
    for c in num_cols:
        med = fit["medians"].get(c, 0.0)
        if pd.isna(med):
            med = 0.0
        df[c] = df[c].fillna(med)

    # 4) 범주형 원핫
    df = pd.get_dummies(df, columns=[c for c in CATEGORICAL_COLS if c in df.columns],
                        dummy_na=False)
    # bool -> int
    dummy_cols = [c for c in df.columns
                  if any(c.startswith(f"{cat}_") for cat in CATEGORICAL_COLS)]
    for c in dummy_cols:
        if df[c].dtype == bool:
            df[c] = df[c].astype(int)

    # 5) 컬럼 정렬/정합 (holdout을 train 컬럼에 맞춤)
    if learning:
        fit["columns"] = list(df.columns)
    else:
        for c in fit["columns"]:
            if c not in df.columns:
                df[c] = 0
        df = df[[c for c in fit["columns"] if c in df.columns]]

    return df, fit


# ----------------------------------------------------------------------------
# 3. 시퀀스 (LSTM용) — (stay, 24, feature)
# ----------------------------------------------------------------------------
def build_sequences(raw_dir: str, stay_order: list[int], labels: dict[int, int],
                    vital_medians: dict[str, float]) -> dict:
    log("\n=== Step 3. 시퀀스 배열 생성 ===")
    stay_set = set(stay_order)

    # vitalPeriodic: heartrate, respiration, sao2
    vp = read_table(
        raw_dir, "vitalPeriodic",
        usecols=["patientunitstayid", "observationoffset"] + VITAL_PERIODIC_COLS,
    )
    vp = vp[
        vp["patientunitstayid"].isin(stay_set)
        & (vp["observationoffset"] >= 0)
        & (vp["observationoffset"] < FIRST_MINUTES)
    ].copy()

    # vitalAperiodic: sbp, mbp
    va = read_table(
        raw_dir, "vitalAperiodic",
        usecols=["patientunitstayid", "observationoffset",
                 "noninvasivesystolic", "noninvasivemean"],
    ).rename(columns={"noninvasivesystolic": "sbp", "noninvasivemean": "mbp"})
    va = va[
        va["patientunitstayid"].isin(stay_set)
        & (va["observationoffset"] >= 0)
        & (va["observationoffset"] < FIRST_MINUTES)
    ].copy()

    vital = vp.merge(va, on=["patientunitstayid", "observationoffset"], how="outer")
    vital["hour"] = (vital["observationoffset"] // 60).astype(int)
    # 시간별 평균
    hourly = vital.groupby(["patientunitstayid", "hour"])[SEQ_VITALS].mean()

    n_stays = len(stay_order)
    n_feat = len(SEQ_VITALS)
    X = np.full((n_stays, FIRST_HOURS, n_feat), np.nan, dtype=np.float32)
    idx_of = {sid: i for i, sid in enumerate(stay_order)}
    for (sid, hour), row in hourly.iterrows():
        if sid in idx_of and 0 <= hour < FIRST_HOURS:
            X[idx_of[sid], hour, :] = row[SEQ_VITALS].to_numpy(dtype=np.float32)

    # 결측 채우기: 시간축 forward-fill -> 남은 값은 train 중앙값 -> 그래도 남으면 0
    for f, name in enumerate(SEQ_VITALS):
        med = vital_medians.get(name, 0.0)
        if pd.isna(med):
            med = 0.0
        for i in range(n_stays):
            col = X[i, :, f]
            # forward fill
            last = np.nan
            for t in range(FIRST_HOURS):
                if np.isnan(col[t]):
                    col[t] = last
                else:
                    last = col[t]
            # backward fill로 앞부분 NaN 처리
            nxt = np.nan
            for t in range(FIRST_HOURS - 1, -1, -1):
                if np.isnan(col[t]):
                    col[t] = nxt
                else:
                    nxt = col[t]
            col[np.isnan(col)] = med
            X[i, :, f] = col

    y = np.array([labels[sid] for sid in stay_order], dtype=np.int64)
    ids = np.array(stay_order, dtype=np.int64)
    log(f"  시퀀스 shape: {X.shape} (stay, time, feature), features={SEQ_VITALS}")
    log(f"  NaN 잔존: {int(np.isnan(X).sum())} (0이어야 정상)")
    return {"X": X, "y": y, "patientunitstayid": ids, "features": np.array(SEQ_VITALS)}


# ----------------------------------------------------------------------------
# 메인
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out_dir or os.path.join(here, "data")
    os.makedirs(out_dir, exist_ok=True)
    raw_dir = find_raw_dir(args.raw_dir)

    np.random.seed(RANDOM_STATE)

    # 1. 병합
    merged = build_merged(raw_dir)

    # 2. 환자 단위 split (uniquepid 기준, 20% holdout)
    log("\n=== Step 2. 환자 단위 holdout 분리 ===")
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, hold_idx = next(
        gss.split(merged, merged[LABEL_COL], groups=merged["uniquepid"])
    )
    raw_train = merged.iloc[train_idx].reset_index(drop=True)
    raw_hold = merged.iloc[hold_idx].reset_index(drop=True)
    assert len(set(raw_train["uniquepid"]) & set(raw_hold["uniquepid"])) == 0
    log(f"  train stays: {len(raw_train)} (사망률 {raw_train[LABEL_COL].mean():.1%})")
    log(f"  holdout stays: {len(raw_hold)} (사망률 {raw_hold[LABEL_COL].mean():.1%})")

    # 3. clean 생성 (train 기준 학습)
    log("\n=== Step 3. clean 전처리 ===")
    clean_train, fit = process_clean(raw_train, fit=None)
    clean_hold, _ = process_clean(raw_hold, fit=fit)
    log(f"  clean(train) shape: {clean_train.shape}")
    log(f"  clean(holdout) shape: {clean_hold.shape}")

    # 4. 파일 구성
    #  eicu_raw.csv   = train stays, 병합만 (결측·이상치 그대로)
    #  eicu_clean.csv = train stays, 전처리 완료
    #  eicu_holdout.csv = holdout stays, 전처리 완료, 정답 제거
    #  _scoring_key.csv = holdout 정답
    eicu_raw = raw_train.copy()
    eicu_clean = clean_train.copy()
    scoring_key = clean_hold[["patientunitstayid", LABEL_COL]].copy()
    eicu_holdout = clean_hold.drop(columns=[LABEL_COL]).copy()

    # 5. 시퀀스 (train stays, clean 행 순서와 일치)
    stay_order = eicu_clean["patientunitstayid"].tolist()
    labels = dict(zip(eicu_clean["patientunitstayid"], eicu_clean[LABEL_COL]))
    vital_medians = {v: fit["medians"].get(f"{v}_mean", np.nan) for v in SEQ_VITALS}
    seq = build_sequences(raw_dir, stay_order, labels, vital_medians)

    # 6. 저장
    log("\n=== Step 4. 저장 ===")
    eicu_raw.to_csv(os.path.join(out_dir, "eicu_raw.csv"), index=False)
    eicu_clean.to_csv(os.path.join(out_dir, "eicu_clean.csv"), index=False)
    eicu_holdout.to_csv(os.path.join(out_dir, "eicu_holdout.csv"), index=False)
    scoring_key.to_csv(os.path.join(out_dir, "_scoring_key.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "eicu_seq.npz"), **seq)

    # 7. 검증
    log("\n=== Step 5. 검증 (assert) ===")
    assert LABEL_COL not in eicu_holdout.columns, "홀드아웃에 정답이 남아있음"
    assert len(set(eicu_raw["uniquepid"]) & set(raw_hold["uniquepid"])) == 0, "환자 겹침"
    assert eicu_clean.isnull().sum().sum() == 0, "clean에 결측 존재"
    assert eicu_raw.isnull().sum().sum() > 0, "raw에 결측이 없음 (교육용이므로 있어야 함)"
    assert seq["X"].shape[0] == len(eicu_clean), "시퀀스 stay 수 불일치"
    assert np.isnan(seq["X"]).sum() == 0, "시퀀스에 NaN 존재"
    log("  ✅ 모든 assert 통과")

    # 8. 요약 리포트
    log("\n=== Step 6. 요약 리포트 ===")
    for fname in ["eicu_raw.csv", "eicu_clean.csv", "eicu_holdout.csv",
                  "_scoring_key.csv", "eicu_seq.npz"]:
        fp = os.path.join(out_dir, fname)
        size_mb = os.path.getsize(fp) / 1e6
        log(f"  {fname:20s} {size_mb:8.2f} MB")

    log("\n  [결측률 상위 10개 — raw 기준]")
    miss = eicu_raw.isnull().mean().sort_values(ascending=False)
    log("    " + miss.head(10).to_string().replace("\n", "\n    "))

    log("\n  [결측 여부 -> 사망률 갈림 (raw 기준, 결측률 5% 이상 컬럼)]")
    rows = []
    for col in eicu_raw.columns:
        if col in ID_COLS + [LABEL_COL]:
            continue
        m = eicu_raw[col].isnull()
        if m.mean() < 0.05 or m.mean() > 0.95:
            continue
        r_miss = eicu_raw.loc[m, LABEL_COL].mean()
        r_have = eicu_raw.loc[~m, LABEL_COL].mean()
        rows.append((col, m.mean(), r_miss, r_have, abs(r_miss - r_have)))
    rep = pd.DataFrame(rows, columns=["col", "missing_rate", "mort_if_missing",
                                      "mort_if_present", "gap"]).sort_values("gap", ascending=False)
    pd.set_option("display.width", 120)
    log("    " + rep.head(12).to_string(index=False).replace("\n", "\n    "))

    log("\n  [재입원 환자 비율]")
    stays_per_pid = merged.groupby("uniquepid")["patientunitstayid"].nunique()
    multi = (stays_per_pid > 1).mean()
    log(f"    2회 이상 입실 환자 비율: {multi:.1%} "
        f"(전체 환자 {len(stays_per_pid)}, 전체 stay {len(merged)})")

    log("\n  [MISSING_FLAG_COLS 결측률 확인]")
    for c in MISSING_FLAG_COLS:
        if c in eicu_raw.columns:
            log(f"    {c:12s} 결측률 {eicu_raw[c].isnull().mean():.1%}")

    log("\n완료.")


if __name__ == "__main__":
    main()
