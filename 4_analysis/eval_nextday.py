# 다음 날 모델 평가 구간 분석. 저장된 예측만 집계, 학습 없음
# 1. 입력별 기여도: 두 모델의 nMAE 차이와 주 단위 block bootstrap 95% 구간
# 2. 오차 분석: 전날 예보 하늘상태별, 실제 발전량 5분위별
# 입력:
# - data/result/track_daily/v5/preds_y_next_trva.csv: 최종 모델 예측 (학습+검증 재학습)
# - data/result/track_daily/v5/preds_y_next.csv: 1단계 모델 예측 (학습 구간만)
# - data/track_daily/samples.csv: 예보 하늘상태
# 출력:
# - data/check/eval_contrib.csv: 입력별 기여도
# - data/check/eval_errors.csv: 구분별 오차

import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import DATA, CHECK, nmae, week_boot

RES = DATA / "result" / "track_daily" / "v5"
FIN = pd.read_csv(RES / "preds_y_next_trva.csv", parse_dates=["date"])    # 최종 모델
TRO = pd.read_csv(RES / "preds_y_next.csv", parse_dates=["date"])         # 1단계 모델

# 평가 행 선택
# 주의: 두 파일의 행 순서 동일 전제, 최종 모델 기준으로 고른 행을 1단계 모델에도 사용
te = (FIN.구간 == "평가").values
F = FIN[te].reset_index(drop=True)
T = TRO[te].reset_index(drop=True)
print(f"평가 표본 {len(F):,}, 최종 앙상블 nMAE {nmae(F.y, F['앙상블 NN+GBM']):.2f}, "
      f"persistence {nmae(F.y, F['지속']):.2f}")


# 1. 입력별 기여도
# (a, b) 비교: a 대비 b의 nMAE 감소량. 양수 시 b 우세
PAIRS = [
    ("NN 발전량만", "NN +날씨"),
    ("NN 발전량만", "NN +영상"),
    ("NN +날씨", "NN +영상"),
    ("NN 발전량만", "NN +예보"),
    ("NN +예보", "NN +예보·LDAPS"),
    ("NN +예보·LDAPS", "NN 전부"),
    ("GBM +예보·LDAPS", "GBM 전부"),
    ("NN 전부", "앙상블 NN+GBM"),
]
rows = [{"비교": f"{a} → {b}"} | week_boot(F.y, F[a], F[b], F.date)
        for a, b in PAIRS]

# 같은 앙상블의 1단계 모델 대비 최종 모델
rows.append({"비교": "앙상블 학습만 → 학습+검증"}
            | week_boot(F.y, T["앙상블 NN+GBM"], F["앙상블 NN+GBM"], F.date))

C = pd.DataFrame(rows).round(2)
C.to_csv(CHECK / "eval_contrib.csv", index=False, encoding="utf-8-sig")
print(C.to_string(index=False))


# 2. 오차 분석
# 예보 하늘상태 일 평균: 1 맑음, 3 구름많음, 4 흐림
S = pd.read_csv(DATA / "track_daily" / "samples.csv", parse_dates=["date"],
                usecols=["code", "date", "f_sky_mean"])
F = F.merge(S, on=["code", "date"], how="left", validate="1:1")
F["e"] = F["앙상블 NN+GBM"] - F.y                                    # 오차. 양수: 과대 예측

# 구분 기준 2가지. 하늘상태 경계 1.5·2.5·3.5, 실제 발전량은 표본 수 기준 5등분
groups = {
    "하늘상태": pd.cut(F.f_sky_mean, [0, 1.5, 2.5, 3.5, 4.1],
                   labels=["맑음", "구름 조금", "구름 많음", "흐림"]),
    "실제 5분위": pd.qcut(F.y, 5,
                      labels=["하위 20%", "20~40%", "40~60%", "60~80%", "상위 20%"]),
}

# 구분별 표본 수, nMAE, 평균 오차, 전체 절대오차 중 몫
E = pd.concat([
    F.groupby(g, observed=True)
     .apply(lambda d: pd.Series({
         "표본": len(d),
         "nMAE %": nmae(d.y, d["앙상블 NN+GBM"]),
         "평균 오차": d.e.mean(),
         "오차 몫 %": 100 * d.e.abs().sum() / F.e.abs().sum(),
     }), include_groups=False)
     .rename_axis("구분")
     .reset_index()
     .assign(기준=k)
    for k, g in groups.items()
]).round(3)
E.to_csv(CHECK / "eval_errors.csv", index=False, encoding="utf-8-sig")
print(E.to_string(index=False))
