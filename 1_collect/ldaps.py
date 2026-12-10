# LDAPS(기상청 국지 수치예보 모델) 일사량 예보 수집. 다음 날 05~20시
# 기상청 API허브 (https://apihub.kma.go.kr) um_grib_pt_tmfc.php, 발전소별 요청
# - 변수 4200: TDSWS 지표 하향 단파복사, 단위 W/m², 직전 1시간 평균
# - 당일 00UTC = 09시 KST 실행, 예측 +20~+35시간 = 다음 날 05~20시 KST
# - 위치: 발전소 위경도에서 가장 가까운 격자점
# 인증키: 실행 폴더의 kma_hub_key.txt(저장소에 미포함)
# 출력:
# - data/weather/ldaps_points.csv: 발전소 × 실행일 × 대상 시각의 일사량

import sys, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import WEATHER, PERIOD, PLANTS

URL = "https://apihub.kma.go.kr/api/typ06/url/um_grib_pt_tmfc.php"
KEY = Path("kma_hub_key.txt").read_text(encoding="utf-8").strip()
OUT = WEATHER / "ldaps_points.csv"
ISSUE = pd.date_range(                      # 실행일. 기간 말일의 전날까지(다음 날 대상이므로)
    PERIOD[0], pd.Timestamp(PERIOD[1]) - pd.Timedelta(days=1))


def fetch(job):
    # 발전소 1곳·실행 시각 1개의 다음 날 05~20시 예보 16행
    # return: [(발전소, 실행 시각, 대상 시각, 일사량 W/m²), ...], 실패 시 빈 목록
    code, tmfc = job
    for _ in range(3):                      # 통신 오류 또는 16개 시각 미달 시 최대 3회 시도
        try:
            # 요청 인자. 출처: 기상청 API허브 수치모델 안내 (https://apihub.kma.go.kr/apiList.do?seqApi=9)
            # group UMKR: UM 한반도모델 1.5km = LDAPS
            # nwp N128: 모델 버전 구분
            # data U: 단일면 자료
            # varn 4200: 변수 그룹 4 단파복사의 200번, 기상청 이름 TDSWS
            # tmfc: 모델 실행 시각 UTC, ef 20,35,1: +20~+35시간 1시간 간격
            # lon·lat: 발전소 위경도, 가장 가까운 격자점 값
            r = requests.get(URL, timeout=180, params={
                "group": "UMKR", "nwp": "N128", "data": "U", "varn": "4200",
                "tmfc": tmfc, "ef": "20,35,1",
                "lon": PLANTS.lon[code], "lat": PLANTS.lat[code], "authKey": KEY})
        except requests.RequestException:
            continue

        # 자료 행 판별: 실행 시각·대상 시각 YYYYMMDDHH로 시작
        rows = [l.split() for l in r.content.decode("euc-kr", errors="replace").splitlines()
                if re.match(r"^\s*\d{10}\s+\d{10}\s", l)]
        if len(rows) == 16:                 # 05~20시 전 시각 존재 시에만 채택
            return [(code, tmfc, t[1], float(t[-1])) for t in rows]    # t[1]: 대상 시각, t[-1]: 예보값

    return []


if __name__ == "__main__":
    # 수신 완료 (발전소, 실행 시각) 생략. 중단 후 재실행 시 이어서 수신
    done = set()
    if OUT.exists():
        old = pd.read_csv(OUT, dtype={"tmfc": str})
        done = set(zip(old.code, old.tmfc))

    # 요청 목록: (발전소, 실행 시각 YYYYMMDD00)
    jobs = [(c, f"{d:%Y%m%d}00") for d in ISSUE for c in PLANTS.index
            if (c, f"{d:%Y%m%d}00") not in done]
    for i in range(0, len(jobs), 500):      # 요청 500개마다 파일에 추가 저장
        with ThreadPoolExecutor(6) as ex:   # 6개 동시 요청
            rows = [r for rs in ex.map(fetch, jobs[i:i + 500]) for r in rs]

        pd.DataFrame(rows, columns=["code", "tmfc", "tmef", "swdn"]).to_csv(
            OUT, mode="a", header=not OUT.exists(), index=False, encoding="utf-8-sig")
        print(f"{i + 500:,} / {len(jobs):,}")   # 완료 요청 수 / 전체 요청 수
