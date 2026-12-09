# 3시간 총 발전량 예측용 표본 생성
# 행: 발전소 × 날짜 × 예측 시각 h, 06~16시
# 정답 y3: h~h+3시 발전량 합 ÷ 설비 용량. 입력은 h시까지 알 수 있는 값만
# 영상은 표에 복사하지 않고 crop_{코드}.npy의 행 번호 idx로 참조 (복사할 경우, 4.5GB)
# 출력:
# - data/track_3h/samples.csv: 표본 표
# - data/track_3h/norm_stats.json: 학습 구간 정규화 통계

import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import DATA, CROPS, HOURS, H8_SCALE, load_hourly

OUT = DATA / "track_3h"
OUT.mkdir(exist_ok=True)
N_SLOT = len(HOURS)                                                    # 하루 시각 수 15, 05~19시
P = load_hourly()                                                      # 시간별 통합 표 (match.py 출력, 관측 결측 보완)
CODES = list(pd.read_csv(CROPS / "crop_meta.csv").code)
DATES = pd.DatetimeIndex(sorted(P.date.unique()))
# 날짜 × 시각별 8호 영상 여부 (5곳 공통)
SAT8 = (P[P.code == CODES[0]].sat == "H08").values.reshape(len(DATES), N_SLOT)

# 정답 y3 계산
P.loc[P.stop_day, "cf"] = np.nan                                       # 정지일 발전량 비움 → 표본에서 제외
P["month"] = P.date.dt.month
gd = P.groupby(["code", "date"])
P["y3"] = P.cf + gd.cf.shift(-1) + gd.cf.shift(-2)                     # h~h+3시 발전량 합

# 과거 발전량 입력
# - cf_l1~cf_l3: 1~3시간 전 발전량 (05시 이전은 0)
# - cf_sofar: 당일 05~h시 누적 발전량
# - y3_yday: 전날 같은 시각의 정답
for k in (1, 2, 3):
    P[f"cf_l{k}"] = gd.cf.shift(k).fillna(0).where(P.cf.notna())       # 정지일 행의 과거 발전량 비움

P["cf_sofar"] = gd.cf.cumsum() - P.cf
P["y3_yday"] = P.groupby(["code", "hour"]).y3.shift(1)

# 계절 입력: 연중 날짜를 sin·cos로 변환 (12월 31일과 1월 1일이 이어지도록)
doy = 2 * np.pi * (P.date.dt.day_of_year - 1) / 365.25
P["doy_sin"], P["doy_cos"] = np.sin(doy), np.cos(doy)

# 관측(전운량·일조·습도)·영상 밝기 입력: h−2, h−1, h시 값
# 영상 밝기 b3·b_half는 8호 보정 전 값. 8호 여부 h8 열도 저장, 3_model/train_3h 입력에는 미포함
P["h8"] = P.sat == "H08"

for v in ["dc10Tca", "ss", "hm", "b3", "b_half", "h8", "has_img"]:     # 1·2시간 전 값 열 추가 (ex. ss_l1 = 1시간 전 일조)
    for k in (1, 2):
        P[f"{v}_l{k}"] = gd[v].shift(k)

# 표본: 예측 시각 06~16시, 정답 있는 행만
S = P[P.hour.between(6, 16) & P.y3.notna()].copy()

# baseline smart persistence: 직전 1시간이 평소의 x배면 다음 3시간도 평소의 x배
# 평소: 학습 구간의 발전소·월·시각별 평균. 평소값 0.02 이하인 새벽은 1배
tr = S.구간 == "학습"
c1 = S[tr].groupby(["code", "month", "hour"]).cf_l1.mean().rename("c1")
c3 = S[tr].groupby(["code", "month", "hour"]).y3.mean().rename("c3")
S = S.join(c1, on=["code", "month", "hour"]).join(c3, on=["code", "month", "hour"])

# 배율은 0~3으로 제한, 이른 아침 과대 배율 방지
S["smart"] = np.where(S.c1 > 0.02, (S.cf_l1 / S.c1.where(S.c1 > 0.02)).clip(0, 3), 1.0) * S.c3

KEEP = (["code", "date", "hour", "구간", "idx", "y3", "smart",
         "cf_l1", "cf_l2", "cf_l3", "cf_sofar", "y3_yday",
         "doy_sin", "doy_cos", "wx_filled"] +
        [f"{v}{s}" for v in ["dc10Tca", "ss", "hm", "b3", "b_half", "h8", "has_img"]
         for s in ("", "_l1", "_l2")])
S = S[KEEP]                                                            # 3_model/train_3h가 쓰는 열만
S.to_csv(OUT / "samples.csv", index=False, encoding="utf-8-sig")
print(f"표본 {len(S):,}행 × {S.shape[1]}열")

# 정규화 통계: 학습 구간 값의 평균·표준편차
# 영상은 메모리 절약을 위해 7장마다 1장, 2픽셀마다 1픽셀만 사용
tr_rows = np.isin(DATES, pd.DatetimeIndex(S[S.구간 == "학습"].date.unique()))   # 학습 구간 날짜 여부
px = []
for code in CODES:
    x = np.load(CROPS / f"crop_{code}.npy", mmap_mode="r")
    v = np.asarray(x[np.repeat(tr_rows, N_SLOT)][::7, ::2, ::2], np.float32)   # 학습 구간 영상 추출
    # 8호 영상 픽셀은 0.944배 보정
    s8 = np.repeat(SAT8[tr_rows].ravel()[::7], v.shape[1] * v.shape[2]).reshape(v.shape)
    v = np.where(s8, v * H8_SCALE, v)
    px.append(v[np.isfinite(v)])

px = np.concatenate(px).astype(np.float64)

# 정규화할 표 열: 식별 열·정답·True/False 열 제외
tab = [c for c in S.columns if c not in ("code", "date", "hour", "구간", "idx", "y3")
       and S[c].dtype != bool]
trS = S[S.구간 == "학습"]
stats = {"img": {"mean": round(float(px.mean()), 4), "std": round(float(px.std()), 4)},
         "h8_scale": H8_SCALE, "computed_on": "학습 구간, 8호 보정 후, 크롭 81×97",
         "tabular": {c: {"mean": round(float(trS[c].mean()), 4),
                         "std": round(float(trS[c].std()), 4)}
                     for c in tab}}
json.dump(stats, open(OUT / "norm_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
