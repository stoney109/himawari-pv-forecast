# 기상청 과거 단기예보 수집. 당일 17시 발표, 다음 날 대상
# API: 기상청 API허브 (https://apihub.kma.go.kr) nph-dfs_shrt_grd
# 인증키: 실행 위치의 kma_hub_key.txt. 키 파일은 github에 업로드하지 않았습니다.
# 출력: data/weather/fcst_points.csv. 전국의 격자점 예보값은 미저장, 발전소 5곳의 중심 격자점 값과 3×3 평균만 저장

import sys, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import WEATHER, PERIOD

URL = "https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-dfs_shrt_grd"
KEY = Path("kma_hub_key.txt").read_text(encoding="utf-8").strip()
OUT = WEATHER / "fcst_points.csv"
PTS = {"IS": (56, 124), "YR": (86, 119), "SC": (101, 120), "BY": (97, 74), "HC": (77, 72)}   # 예보 격자 nx, ny

# 요청 요소와 시각. 시각은 예보 대상인 다음 날 KST
# - SKY 하늘상태 1 맑음 / 3 구름많음 / 4 흐림: 06·09·12·15·18시
# - POP 강수확률 n%, PTY 강수형태 0 없음 / 1 이상 비·눈: 09·12·15시
# - REH 습도 n%: 12시
# 3시간 간격: 2021-06-28 개편 전 동네예보는 3시간 간격, 개편 후 단기예보는 1시간 간격. 두 체계 통일을 위한 수집
VARS = [("SKY", [6, 9, 12, 15, 18]), ("POP", [9, 12, 15]), ("PTY", [9, 12, 15]), ("REH", [12])]
ISSUE = pd.date_range(                      # 발표일. 다음 날 대상이므로 기간 말일의 전날까지
    PERIOD[0], pd.Timestamp(PERIOD[1]) - pd.Timedelta(days=1))
MAX_CALLS = 13000                           # 일일 한도 2만 회·5GB. 13,000회 × 341KB ≈ 4.4GB (2일에 걸쳐 수집함)


def fetch(job):
    # 격자 149×253에서 5곳 값 추출. 값 위치 [ny−1, nx−1]
    # return: [(요소, 발표 시각, 대상 시각, 발전소, 중심 값, 3×3 평균), ...] 5행, 실패 시 빈 목록
    var, tmfc, tmef = job
    for _ in range(3):                      # 통신 오류 시 최대 3회 시도
        try:
            r = requests.get(URL, params={"tmfc": tmfc, "tmef": tmef, "vars": var, "authKey": KEY},
                             timeout=90)
        except requests.RequestException:
            continue

        # HTTP 응답 형태가 text. 소수 형태의 숫자만 추출하여 격자 값으로 저장
        vals = re.findall(r"-?\d+\.\d+", r.content.decode("euc-kr", errors="replace"))
        if len(vals) != 149 * 253:          # 격자 수 불일치 시 재시도 없이 빈 목록
            return []

        G = np.array(vals, float).reshape(253, 149)
        G[G <= -90] = np.nan                # −99: 결측

        with np.errstate(all="ignore"):     # 3×3 전부 결측 시 nanmean 경고 억제
            return [(var, tmfc, tmef, c, G[ny - 1, nx - 1],
                     round(float(np.nanmean(G[ny - 2:ny + 1, nx - 2:nx + 1])), 3))
                    for c, (nx, ny) in PTS.items()]

    return []


if __name__ == "__main__":
    # 수신 완료 (요소, 발표, 대상) 조합. 중단 후 재실행 시 이어서 수신
    done = set()
    if OUT.exists():
        old = pd.read_csv(OUT, dtype={"tmfc": str, "tmef": str})
        done = set(zip(old["var"], old.tmfc, old.tmef))

    # 요청 목록: (요소, 발표 D일 17시, 대상 D+1일 h시)
    jobs = [(v, f"{d:%Y%m%d}17", f"{d + pd.Timedelta(days=1):%Y%m%d}{h:02d}")
            for v, hs in VARS for d in ISSUE for h in hs]
    jobs = [j for j in jobs if j not in done][:MAX_CALLS]       # 잔여분은 다음 날 재실행

    for i in range(0, len(jobs), 1000):     # 요청 1,000개마다 CSV에 추가 저장 (요청 한도에 다라 중간 저장 용도)
        with ThreadPoolExecutor(4) as ex:   # 4개 동시 요청
            rows = [r for rs in ex.map(fetch, jobs[i:i + 1000]) for r in rs]

        pd.DataFrame(rows, columns=["var", "tmfc", "tmef", "code", "center", "mean3"]).to_csv(
            OUT, mode="a", header=not OUT.exists(), index=False, encoding="utf-8-sig")
        print(f"{i + 1000:,} / {len(jobs):,}")  # 완료 요청 수 / 전체 요청 수
