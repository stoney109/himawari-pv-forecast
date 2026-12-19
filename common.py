# 여러 스크립트의 공통 설정·평가 함수. 데이터 경로: 실행 위치 기준 data/ 또는 환경 변수 DATA_DIR

import os
from pathlib import Path
import numpy as np, pandas as pd

DATA = Path(os.environ.get("DATA_DIR", "data"))
# 하위 폴더: 한반도 영상, 발전량 원본, 기상 자료, 발전소 주변 크롭, 점검 산출물
KOREA, GEN, WEATHER, CROPS, CHECK = (DATA / k for k in
                                     ("korea", "generation", "weather", "crops", "check"))

PERIOD = ("2021-06-01", "2026-02-28")    # 전체 기간
# 시간 분할. 학습 33개월, 검증·평가 각 12개월. 평가 구간은 최종 1회만 사용
SPLITS = {"학습": ("2021-06-01", "2024-02-29"),
          "검증": ("2024-03-01", "2025-02-28"),
          "평가": ("2025-03-01", "2026-02-28")}
HOURS = list(range(5, 20))          # 영상 시각 05~19시, 일 15시각
H8_SCALE = 0.944                    # 8호 밝기 × 0.944 = 9호 기준. 출처: 2_preprocess/h8_h9_ratio.py

# 발전소 5곳. file_kw: 원본 CSV 파일명 식별 문자열
# cap_kw: 설비 용량 kW, 발전량 ÷ 용량 정규화용. lat·lon: 영상 크롭 중심 선택용, 모델 입력에서 제외
PLANTS = pd.DataFrame([
    dict(code="IS", name="인천수산정수장", file_kw="인천수산정수장", cap_kw=998.0, lat=37.43648, lon=126.7295),
    dict(code="YR", name="영월철도부지", file_kw="영월철도부지", cap_kw=1190.7, lat=37.1633, lon=128.4900),
    dict(code="SC", name="삼척소내 1호기", file_kw="삼척소내", cap_kw=999.0, lat=37.1902, lon=129.3387),
    dict(code="BY", name="부산역선상주차장", file_kw="부산역선상주차장", cap_kw=834.0, lat=35.11583, lon=129.0429),
    dict(code="HC", name="화촌주민참여형", file_kw="화촌", cap_kw=999.6, lat=35.0398, lon=127.8766),
]).set_index("code")

# 발전소별 기상청 ASOS 후보 지점. 최종 지점은 2_preprocess/match.py가 학습 구간 일조 상관으로 선택
STN_CAND = {"IS": [112], "YR": [121], "SC": [106, 130, 216], "BY": [159], "HC": [192, 295, 266]}


def split_of(dates):
    # 날짜 -> 구간 이름, 기간 밖 None
    d = pd.DatetimeIndex(dates)
    out = np.full(len(d), None, object)
    for k, (a, b) in SPLITS.items():
        out[(d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))] = k

    return out


def load_hourly():
    # 2_preprocess/match.py의 시간별 표 + 관측 결측 보완. 다음 날·3시간 전처리 공통
    # 1. 같은 날 안 앞뒤 값이 있는 결측: 선형 보간, 연속 결측은 앞 3시간까지
    # 2. 일조 잔여 결측: 0. 대부분 일출 전·일몰 후인 05~07시·19시
    # 3. 나머지: 학습 구간의 같은 발전소·월·시각 평균
    # return: 시간별 표. wx_filled = 행별 보완 결측 수
    df = (pd.read_csv(CHECK / "hourly_all.csv", parse_dates=["datetime_kst", "date"])
          .sort_values(["code", "idx"]).reset_index(drop=True))
    cols = ["dc10Tca", "ss", "hm", "ta", "td"]
    raw_na = df[cols].isna()                                # 보완 전 결측 위치, wx_filled 계산용
    g = df.groupby(["code", "date"], group_keys=False)

    for c in cols:
        df[c] = g[c].apply(lambda s: s.interpolate(limit=3, limit_area="inside"))   # 1. 선형 보간

    df.loc[df.ss.isna(), "ss"] = 0.0                        # 2. 일조 잔여 결측 0
    tr = df[df.구간 == "학습"]
    key = pd.MultiIndex.from_arrays([df.code, df.date.dt.month, df.hour])

    for c in ["dc10Tca", "hm", "ta", "td"]:
        m = tr.groupby(["code", df.date.dt.month[tr.index], "hour"])[c].mean()     # 3. 학습 구간 평균
        df[c] = df[c].fillna(pd.Series(m.reindex(key).values, index=df.index))

    df["wx_filled"] = (raw_na & df[cols].notna()).sum(axis=1)
    return df


def nmae(y, p):
    # 단위: %. Σ|예측 − 실제| ÷ Σ실제. 이유: 저발전 시각의 오차율 과대 방지
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 100 * np.abs(p - y).sum() / y.sum()


def week_boot(y, pa, pb, dates, n_boot=2000, seed=0):
    # a 대비 b의 nMAE 감소량과 주 단위 block bootstrap 95% 구간. 단위: %p, 양수 시 b 우세
    # 이유: 같은 날 5곳의 날씨 공유, 수일간 날씨 지속으로 표본 비독립. 주 단위 블록 복원 추출
    # return: {감소 %p, 95% 하한, 95% 상한, 판정}. 판정: 95% 구간이 0을 포함하지 않으면 유의
    y, pa, pb = (np.asarray(v, float) for v in (y, pa, pb))
    w = pd.to_datetime(pd.Series(dates)).dt.to_period("W").astype(str).to_numpy()
    # g: 주별 [a·b 절대오차 차이 합, 실제 합]
    g = pd.DataFrame({"d": np.abs(pa - y) - np.abs(pb - y),
                      "y": y, "w": w}).groupby("w").sum().to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))   # 주 단위 복원 추출 n_boot회
    b = g[i, 0].sum(1) / g[i, 1].sum(1) * 100
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"감소 %p": g[:, 0].sum() / g[:, 1].sum() * 100, "95% 하한": lo, "95% 상한": hi,
            "판정": "유의" if lo > 0 or hi < 0 else "구분 안 됨"}
