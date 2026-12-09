# 기상청 ASOS(종관기상관측) 시간자료 수집
# 공공데이터포털 기상청_지상(종관, ASOS) 시간자료 조회서비스 (https://www.data.go.kr/data/15057210/openapi.do)
# 인증키: 실행 폴더의 kma_key.txt, 저장소에 미포함
# 출력:
# - data/weather/asos_{지점}_{연도}.csv: 지점·연도별 시간자료
# - data/weather/asos_hourly.csv: 전체 합본

import sys, os, time
from pathlib import Path
import pandas as pd, requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import WEATHER, PERIOD, STN_CAND

URL = "http://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
PAGE = 999                                  # 요청당 행 수
kf = Path("kma_key.txt")                    # 인증키 파일
KEY = requests.utils.unquote(               # 포털에서 발급한 인코딩 키 → 원문으로 디코딩
    os.environ.get("KMA_KEY") or kf.read_text(encoding="utf-8").strip())


def fetch_page(stn, a, b, page):
    # 지점 stn의 a~b일 시간자료 중 page번째 페이지 요청. a·b: YYYYMMDD, page: 1부터, 페이지당 PAGE행
    # return: (행 목록, 전체 행 수)
    # 통신 오류 시 최대 3회 시도. JSON 아닌 응답 또는 오류 코드는 재시도 없이 오류 발생
    for k in range(3):
        try:
            r = requests.get(URL, timeout=30, params={
                "serviceKey": KEY, "pageNo": page, "numOfRows": PAGE, "dataType": "JSON",
                "dataCd": "ASOS", "dateCd": "HR", "stnIds": stn,
                "startDt": a, "startHh": "00", "endDt": b, "endHh": "23"})
        except requests.RequestException:
            time.sleep(3 * (k + 1))                     # 통신 오류마다 3·6·9초 대기
            continue

        if not r.text.lstrip().startswith("{"):   # 키 오류·호출 한도 초과 시 JSON 아닌 응답
            raise RuntimeError(f"JSON 아닌 응답, 키 또는 한도 확인 필요: {r.text[:300]}")

        j = r.json()["response"]
        if j["header"]["resultCode"] == "03":           # 03: 자료 없음
            return [], 0

        if j["header"]["resultCode"] != "00":           # 00: 정상
            raise RuntimeError(j["header"]["resultMsg"])

        return j["body"]["items"]["item"], int(j["body"]["totalCount"])

    raise RuntimeError("통신 실패")                      # 3회 모두 통신 오류


if __name__ == "__main__":
    # 지점·연도별 수집. 요청 기간을 1년 단위로 나눠 파일 1개씩 저장
    WEATHER.mkdir(parents=True, exist_ok=True)
    y0, y1 = int(PERIOD[0][:4]), int(PERIOD[1][:4])    # 수집 연도 2021~2026

    for stn in sorted({s for v in STN_CAND.values() for s in v}):     # 발전소 5곳의 후보 지점 9곳
        for y in range(y0, y1 + 1):
            fp = WEATHER / f"asos_{stn}_{y}.csv"
            if fp.exists():                 # 중단 후 재실행 시 수신 완료 연도 생략
                continue

            # 요청 기간: 그 연도 중 전체 기간에 속한 날짜
            a, b = (max(f"{y}0101", PERIOD[0].replace("-", "")),
                    min(f"{y}1231", PERIOD[1].replace("-", "")))

            # 페이지 단위 수신. 받은 행 수가 전체 행 수에 도달하거나 빈 응답이면 수신 종료
            items, page, total = [], 1, None
            while total is None or len(items) < total:
                got, total = fetch_page(stn, a, b, page)
                if not got:
                    break

                items += got
                page += 1
                time.sleep(0.1)

            pd.DataFrame(items).to_csv(fp, index=False, encoding="utf-8-sig")
            print(stn, y, len(items))               # 지점, 연도, 받은 행 수

    # 지점·연도 파일 → 합본
    W = pd.concat([pd.read_csv(f, low_memory=False)
                   for f in sorted(WEATHER.glob("asos_*_*.csv"))],
                  ignore_index=True)
    W["tm"] = pd.to_datetime(W.tm)                  # tm: 관측 시각 (일조·일사·강수는 직전 1시간 누적값)
    W.to_csv(WEATHER / "asos_hourly.csv", index=False, encoding="utf-8-sig")
