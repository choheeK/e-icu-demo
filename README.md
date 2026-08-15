# eICU Demo — 의료 머신러닝 통합 실습용 데이터

2026-08-22 「의료 머신러닝 통합 실습」 강의 실습 데이터입니다.
ICU 원내 사망 여부(이진 분류)를 예측하는 실습에 사용합니다.

## 출처

eICU Collaborative Research Database Demo v2.0.1
PhysioNet — https://physionet.org/content/eicu-crd-demo/2.0.1/

데이터 출처: eICU Collaborative Research Database Demo v2.0.1, PhysioNet (ODbL v1.0)

## 라이선스

원본 및 본 가공 데이터는 **Open Data Commons Open Database License (ODbL) v1.0** 을 따릅니다.
가공본 재배포가 허용되며, 조건은 **출처 표기 + 동일 라이선스 유지**입니다.
라이선스 원문은 `LICENSE` 파일과 아래 링크를 참고하세요.
https://physionet.org/content/eicu-crd-demo/view-license/2.0.1/

## 파일 설명

`data/` 폴더에 있습니다. 노트북에서는 raw URL로 직접 불러옵니다.

| 파일 | 내용 | 쓰이는 노트북 |
| --- | --- | --- |
| `eicu_raw.csv` | 병합만 한 상태. 결측·이상치 그대로 | `00_setup`, `01_preprocessing` |
| `eicu_clean.csv` | Block 1 전처리를 모두 적용한 정답본 | `02_modeling`, `03_tuning_leaderboard` |
| `eicu_seq.npz` | LSTM용 3차원 시퀀스 배열 `(stay, time, feature)` | `02_modeling` |
| `eicu_holdout.csv` | 리더보드 채점용. **정답 컬럼 없음** | `03_tuning_leaderboard` |

로드 예시:

```python
import pandas as pd
BASE_URL = "https://raw.githubusercontent.com/choheeK/e-icu-demo/main/data/"
df = pd.read_csv(BASE_URL + "eicu_raw.csv")
```

## 재현

`prepare_data.py`를 실행하면 원본에서 동일한 파일을 다시 생성할 수 있습니다.

```bash
# 1. PhysioNet에서 eICU demo 원본을 raw/ 아래에 내려받아 압축 해제
# 2. 실행
python prepare_data.py --out-dir ./data
```

랜덤 시드(`random_state=42`)가 고정되어 있어 결과가 재현됩니다.
