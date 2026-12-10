# 다음 날 모델 한계 근거 집계. 저장된 평가 예측만 사용, 학습 없음
# 1. LDAPS 일사 예보 오차와 발전량 예측 오차의 상관. 관측 일사가 있는 인천·부산·진주 지점의 발전소 3곳
# 2. 실제 발전량 5분위별 평균 오차
# 입력:
# - data/result/track_daily/v5/preds_y_next_trva.csv: 최종 모델 예측
# - data/track_daily/samples.csv: LDAPS 일사 예보 일 합계
# - data/weather/asos_hourly.csv: 관측 일사
# 출력:
# - data/check/limits_fcst_err.csv: 표본별 일사 예보 오차와 발전량 예측 오차
# - data/check/limits_bias.csv: 5분위별 평균 오차

import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import DATA, WEATHER, CHECK, nmae

STN = {"IS": 112, "BY": 159, "HC": 192}         # 발전소 코드 -> 관측 일사가 있는 ASOS 지점 번호
FINAL = "앙상블 NN+GBM"

P = (pd.read_csv(DATA / "result/track_daily/v5/preds_y_next_trva.csv")
       .query("구간 == '평가'"))
S = pd.read_csv(DATA / "track_daily/samples.csv", usecols=["code", "date", "ld_sum"])
P = P.merge(S, on=["code", "date"], how="left", validate="1:1")
P["err"] = P[FINAL] - P.y                       # 발전량 예측 오차. 양수: 과대 예측


# 1. 일사 예보 오차와 발전량 예측 오차의 상관
# 관측 일사 일 합계. ASOS 일사는 관측 시각 직전 1시간 합, 06~20시 값 = 05~20시 발전 구간
A = pd.read_csv(WEATHER / "asos_hourly.csv",
                usecols=["tm", "stnId", "icsr"], parse_dates=["tm"])
A = A[A.stnId.isin(STN.values()) & A.tm.dt.hour.between(6, 20)]

# 10~16시 7시간이 모두 있는 날만 사용
mid = (A[A.tm.dt.hour.between(10, 16)]
       .groupby(["stnId", A.tm.dt.date]).icsr.count())
D = (A.groupby(["stnId", A.tm.dt.date]).icsr.sum()
      .div(3.6)                                 # MJ/m² -> kWh/m²
      .rename("obs")[mid[mid == 7].index])
D = D.rename_axis(["stn", "day"]).reset_index()

# 발전소 3곳 예측과 예측 대상일의 관측 일사 결합
Q = P[P.code.isin(STN)].copy()
Q["stn"] = Q.code.map(STN)
Q["day"] = (pd.to_datetime(Q.date) + pd.Timedelta(days=1)).dt.date    # 예측 대상일 = 표본 날짜 다음 날
Q = Q.merge(D, on=["stn", "day"], validate="m:1")
Q["ld"] = Q.ld_sum / 1000                       # LDAPS 일 합계, Wh/m² -> kWh/m²
Q["ferr"] = Q.ld - Q.obs                        # 일사 예보 오차. 양수: 과대 예보
print(f"표본 {len(Q)} | LDAPS·관측 상관 {Q.ld.corr(Q.obs):.2f} | "
      f"일사 예보 오차와 발전량 예측 오차의 Pearson {Q.ferr.corr(Q.err):.2f}")

# 상관 95% 구간. 주 단위 block bootstrap
# ISO 주별로 나눈 표본에서 주를 1,000회 복원 추출, 회마다 상관 재계산
G = [g for _, g in Q.groupby(pd.to_datetime(Q.date).dt.strftime("%G-%V"))]
rng = np.random.default_rng(0)
r = [pd.concat([G[i] for i in rng.integers(len(G), size=len(G))])
       .pipe(lambda x: x.ferr.corr(x.err))
     for _ in range(1000)]
print("Pearson 95%", np.percentile(r, [2.5, 97.5]).round(2))

# 일사 예보 절대오차 3등분별 발전량 예측 오차
Q["일사 예보 오차"] = pd.qcut(Q.ferr.abs(), 3, labels=["작음", "중간", "큼"])
print(Q.groupby("일사 예보 오차", observed=True)
       .apply(lambda q: pd.Series({
           "표본": len(q),
           "nMAE %": nmae(q.y, q[FINAL]),
           "MAE": q.err.abs().mean(),
       }), include_groups=False)
       .round(2))
Q[["code", "date", "day", "ld", "obs", "ferr", "y", FINAL, "err"]].to_csv(
    CHECK / "limits_fcst_err.csv", index=False, encoding="utf-8-sig")


# 2. 실제 발전량 5분위별 평균 오차. 하위는 과대, 상위는 과소 예측
P["q5"] = pd.qcut(P.y, 5, labels=range(1, 6))   # 1: 하위 20%, 5: 상위 20%
T = P.groupby("q5", observed=True).agg(
    n=("y", "size"),
    실제=("y", "mean"),
    예측=(FINAL, "mean"),
    편향=("err", "mean"),
)
T.to_csv(CHECK / "limits_bias.csv", encoding="utf-8-sig")
print(T.round(2))
