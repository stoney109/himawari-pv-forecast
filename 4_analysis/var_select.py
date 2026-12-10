# 다음 날 모델 입력 선별 근거 계산. GBM, 검증 구간만 사용 (평가 구간은 불러온 직후 제외)
# 채택 입력: 최종 입력에서 뺄 때 nMAE 증가
# 제외 후보: 최종 입력에 더할 때 nMAE 감소
# 판정: 증감량의 주 단위 block bootstrap 95% 구간이 0 초과 시 유의
# 입력:
# - data/track_daily/samples.csv: 다음 날 모델 표본 표
# - data/weather/asos_hourly.csv: 제외 후보 적설·기압
# 출력:
# - data/check/var_select_val.csv: 입력 종류별 nMAE와 95% 구간

import sys
from pathlib import Path
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import DATA, WEATHER, CHECK, HOURS, nmae, week_boot

SEED = 42                                                       # GBM·bootstrap 공통 seed
STN = {"IS": 112, "YR": 121, "SC": 130, "BY": 159, "HC": 192}   # 2_preprocess/match.py가 고른 ASOS 지점

S = pd.read_csv(DATA / "track_daily" / "samples.csv", parse_dates=["date"])
S = S[S.구간.isin(["학습", "검증"])].copy()


# 제외 후보 입력. 모두 D일 20시 전 입수 가능
W = pd.read_csv(WEATHER / "asos_hourly.csv", encoding="utf-8-sig",
                usecols=["tm", "stnId", "dsnw", "ps"], parse_dates=["tm"])
W = W[W.stnId.isin(STN.values()) & W.tm.dt.hour.le(19)]
W["date"], W["hour"] = W.tm.dt.normalize(), W.tm.dt.hour

# 적설: 19시까지 최대값, 결측 0
snow = W.groupby(["stnId", "date"]).dsnw.max().fillna(0).rename("snow")

# 기압 변화: 해면기압 19시 − 09시
ps = W[W.hour.isin([9, 19])].pivot_table(index=["stnId", "date"], columns="hour", values="ps")
dps = (ps[19] - ps[9]).rename("dps")

S["stnId"] = S.code.map(STN)
S = S.join(snow, on=["stnId", "date"]).join(dps, on=["stnId", "date"])

# 2-3일 전 총량은 날짜 k일 뒤로 이동 후 결합 -> D일 행에 D-k일 총량
# 1일 전 총량은 기존 입력에 포함
Y = S[["code", "date", "y_today"]]
for k in (2, 3):
    S = S.merge(Y.assign(date=Y.date + pd.Timedelta(days=k))
                 .rename(columns={"y_today": f"tot_m{k}"}),
                on=["code", "date"], how="left")


# 학습 표본: 당일 또는 다음 날이 의심일인 표본 제외, 검증 구간은 제외 없음
# train_nextday와 학습 표본 수 1개 차이 (train_nextday는 정답 결측 행 제거 후 의심일 판정)
S = S.sort_values(["code", "date"])
sus = S.suspect.fillna(False).astype(bool)
sus = sus | sus.groupby(S.code).shift(-1, fill_value=False)     # 다음 날 의심일 여부 추가
keep = S.y_next.notna()
S, sus = S[keep].reset_index(drop=True), sus[keep].to_numpy()
tr, va = (((S.구간 == "학습") & ~sus).to_numpy(),
          (S.구간 == "검증").to_numpy())


# 입력 종류별 열 목록
pre = lambda *p: [c for c in S if c.startswith(p)]               # 접두어로 시작하는 열
GEN = ["doy_sin", "doy_cos", "lag1_total", "mean7_total", "y_today"]   # 시기, 발전 기록

# 기상 관측: 발전소 지점 일 요약, 9개 지점 저녁 요약, 시각별 전운량·일조·습도
OBS = (["ta_day", "td_day", "rain_day"] + pre("reg_")
       + [f"{v}{h:02d}" for v in ("tca", "ss", "hm") for h in HOURS])

# 위성 영상: 한반도 구역 밝기, 시각별 발전소 주변 밝기 요약
IMG = pre("gw") + [f"{v}{h:02d}" for v in ("bs", "bh") for h in HOURS]

FC, LD = pre("f_"), pre("ld_")                                  # 단기예보, LDAPS 일사량

# 최종 입력: train_nextday의 GBM 전부와 같은 입력
ALL = (GEN + ["ta_day", "td_day", "rain_day"]
       + pre("reg_", "gw", "f_", "ld_")
       + [f"{v}{h:02d}" for v in ("tca", "ss", "hm", "bs", "bh") for h in HOURS])

y = S.y_next.to_numpy()
yv, dv = y[va], S.date[va]


def fit(cols):
    # 학습 구간으로 GBM 학습 후 검증 구간 예측값 return
    # 학습 표본 1만 개 미만 -> early stopping 꺼짐, 트리 500개 전부 학습
    m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                      l2_regularization=1.0,
                                      loss="absolute_error", random_state=SEED)
    return (m.fit(S.loc[tr, cols].astype(float), y[tr])
             .predict(S.loc[va, cols].astype(float)))


def row(kind, name, n, without, with_):
    # 결과 1행: 구분, 입력, 열 수, 없을 때·있을 때 nMAE, 감소량과 95% 구간
    b = week_boot(yv, without, with_, dv, n_boot=2000, seed=SEED)
    return [kind, name, n, nmae(yv, without), nmae(yv, with_),
            b["감소 %p"], b["95% 하한"], b["95% 상한"]]


full = fit(ALL)
print("최종 입력 nMAE", round(nmae(yv, full), 2), "| 열", len(ALL))

# 채택 입력: 최종 입력에서 입력 종류 하나씩 제거
rows = [row("채택", name, len(cols), fit([c for c in ALL if c not in set(cols)]), full)
        for name, cols in (("단기예보", FC),
                           ("LDAPS 일사량", LD),
                           ("위성 영상 + 기상 관측", IMG + OBS),
                           ("위성 영상", IMG),
                           ("기상 관측", OBS))]

# 제외 후보: 최종 입력에 하나씩 추가
rows += [row("제외", name, len(cols), full, fit(ALL + cols))
         for name, cols in (("적설", ["snow"]),
                            ("기압 변화", ["dps"]),
                            ("2·3일 전 총량", ["tot_m2", "tot_m3"]))]

# 하·상: 감소량 95% 구간 하한·상한
T = pd.DataFrame(rows, columns=["구분", "입력", "열 수", "없을 때", "있을 때",
                                "감소 %p", "하", "상"]).round(2)
T.to_csv(CHECK / "var_select_val.csv", index=False, encoding="utf-8-sig")
print(T.to_string(index=False))
