# 히마와리 8호 -> 9호 밝기 보정값 계산. 두 위성 동시 운영 기간 2022-12-01~13에 같은 시각 찍은 영상 비교
# 37개 시각 비교 결과, 8호 반사도 1% 초과 픽셀의 9호 ÷ 8호 중앙값 -> common.H8_SCALE 0.944. 시각별 중앙값 범위 0.942~0.949
# JMA(일본 기상청) 공식 회귀 기울기 0.977이 한반도 영역·2km 축소 영상과 맞지 않아 보정값을 다시 계산
# 출력:
# - data/check/h8_h9_pairs.csv: 시각별 회귀 기울기·밝기 비율·상관계수

import sys, datetime as dt
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import KOREA, CHECK
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "1_collect"))   # 1_collect/satellite.py 불러오기용
from satellite import url_of, fetch

# 후보 39개: 12월 1~13일 × 01·03·05시 UTC = 10·12·14시 KST
cand = [dt.datetime(2022, 12, d, h) for d in range(1, 14) for h in (1, 3, 5)]

# 8호·9호 파일이 모두 있는 시각만 선택, HEAD 요청으로 존재 여부만 확인
pairs = [t for t in cand
         if all(requests.head(url_of(s, t), timeout=30).status_code == 200 for s in "89")]

# 시각별 8호·9호 영상 2장 다운로드, 2km 축소·float32
with ThreadPoolExecutor(4) as ex:
    imgs = list(ex.map(lambda t: (fetch("8", t, np.float32)[0], fetch("9", t, np.float32)[0]),
                       pairs))

g = np.load(KOREA / "grid.npz")                             # 한반도 영상 픽셀별 위경도
land = (g["lon"] >= 126.8) & (g["lon"] <= 128.5) & (g["lat"] >= 34.9) & (g["lat"] <= 35.9)   # 내륙 영역: 광주~진주 일대

# 시각마다 8호·9호 영상 2장을 비교
# 회귀 기울기·절편, 9호 ÷ 8호 비율 중앙값(전체·내륙), 8호·9호 값의 상관계수
rows, ratio = [], []
for t, (a8, a9) in zip(pairs, imgs):
    m = np.isfinite(a8) & np.isfinite(a9) & (a8 > 1)        # 8호 반사도 1% 초과 픽셀만 (0으로 나누기 방지)
    s, b = np.polyfit(a8[m], a9[m], 1)                      # 회귀 기울기·절편, JMA 값 0.977과 비교용
    l8, l9 = a8[land], a9[land]
    k = l8 > np.nanpercentile(l8, 20)                       # 내륙 픽셀 중 밝은 80%만 사용
    ratio.append(a9[m] / a8[m])                             # 전체 시각 통합 중앙값 계산용
    rows.append({"utc": t, "kst_hour": t.hour + 9, "n": int(m.sum()),
                 "slope": round(s, 4), "intercept": round(b, 3),
                 "ratio_all_median": round(float(np.median(a9[m] / a8[m])), 4),
                 "ratio_land_median": round(float(np.nanmedian(l9[k] / l8[k])), 4),
                 "corr": round(float(np.corrcoef(a8[m], a9[m])[0, 1]), 4)})

P = pd.DataFrame(rows)
P.to_csv(CHECK / "h8_h9_pairs.csv", index=False, encoding="utf-8-sig")

# 최종 보정값: 전체 시각 픽셀의 9호 ÷ 8호 중앙값
print(f"{len(P)}쌍, 9호 ÷ 8호 중앙값 {np.median(np.concatenate(ratio)):.4f}")
