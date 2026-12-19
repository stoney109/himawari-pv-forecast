# 히마와리 8·9호 B03 가시 영상 수집. 한반도 영역, 2km, 월별 npz
# NOAA(미국 해양대기청) Open Data Dissemination (https://registry.opendata.aws/noaa-himawari/), s3://noaa-himawari8, s3://noaa-himawari9
# 출력:
# - data/korea/korea_YYYY-MM.npz: 월별 영상
# - data/korea/grid.npz: 픽셀별 위경도
# - data/check/frames_saved.csv: 저장 영상 목록

import sys, bz2, gc, os, datetime as dt
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from satpy import Scene
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import KOREA, CHECK, PERIOD, HOURS

BAND, SEG = "B03", "S0210"                  # 0.64µm 가시 채널, 한반도가 들어 있는 북쪽 2번째 구역
REGION = (124.0, 33.0, 132.0, 40.0)         # 서쪽 경도, 남쪽 위도, 동쪽 경도, 북쪽 위도
OFFSETS = (0, -10, 10, -20, 20)             # 정각 파일 부재 시 탐색 순서 (단위: 분)
H9_START = dt.datetime(2022, 12, 13, 5)     # 9호 정식 운영 시작, UTC
H8_BACKUP = (dt.datetime(2025, 10, 11, 23), dt.datetime(2025, 11, 26, 5))   # 8호 대체 운영 기간, UTC


def key_of(sat, t):
    # NOAA 저장소 파일 경로 (t: UTC)
    # FLDK: 전구 영상, R05: 0.5km 해상도, S0210: 전구 영상을 남북 10개 구역으로 나눈 파일 중 북쪽 2번째
    return (f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/"
            f"HS_H0{sat}_{t:%Y%m%d_%H%M}_{BAND}_FLDK_R05_{SEG}.DAT.bz2")


def url_of(sat, t):
    # NOAA 공개 S3 저장소의 파일 주소 (sat: 8 또는 9)
    return f"https://noaa-himawari{sat}.s3.amazonaws.com/{key_of(sat, t)}"


def find(t_kst):
    # 정각 기준으로 실제 파일 탐색. 시차 작은 순, 같은 시차에서는 운영 위성 우선
    # return: (위성, UTC 시각, 차이 분), 전부 부재 시 None
    t0 = t_kst - dt.timedelta(hours=9)

    # 9호 운영 전과 8호 대체 운영 기간은 8호 우선
    main = "8" if t0 < H9_START or H8_BACKUP[0] <= t0 < H8_BACKUP[1] else "9"

    for off in OFFSETS:   # 정각 -> ±10분 -> ±20분 순 탐색
        t = t0 + dt.timedelta(minutes=off)
        for sat in (main, "9" if main == "8" else "8"):   # 운영 위성 먼저, 파일 없으면 다른 위성
            if requests.head(url_of(sat, t), timeout=30).status_code == 200:   # HEAD 요청으로 파일 존재만 확인
                return sat, t, off

    return None


def shrink(a):
    # 0.5km -> 2km, 4×4 픽셀 평균
    h, w = a.shape[0] // 4 * 4, a.shape[1] // 4 * 4
    return a[:h, :w].reshape(h // 4, 4, w // 4, 4).mean(axis=(1, 3))


def fetch(sat, t, dtype=np.float16):
    # 다운로드 -> 압축 해제 -> 한반도 영역 크롭 -> 2km 축소 -> 원본 삭제
    for k in range(3):
        try:
            r = requests.get(url_of(sat, t), timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if k == 2:   # 3번째 시도도 실패 시 오류 전달
                raise

    path = str(KOREA / key_of(sat, t).split("/")[-1][:-4])     # satpy가 파일명으로 형식 판별
    open(path, "wb").write(bz2.decompress(r.content))
    scn = Scene([path], reader="ahi_hsd")
    scn.load([BAND])                                           # satpy 기본 보정값: 반사도, 단위 %
    reg = scn.crop(ll_bbox=REGION)[BAND]
    img, area = shrink(reg.values).astype(dtype), reg.attrs["area"]
    del scn, reg
    gc.collect()
    os.remove(path)
    return img, area


def extract_month(ym):
    # 월별 정시 영상 -> npz
    # x: 영상 (장 수, 281, 384), 반사도 %
    # t: 정시 KST
    # used_kst: 실제 사용 영상 시각
    # sat: 위성
    # offset_min: 정시와의 차이 분
    fp = KOREA / f"korea_{ym}.npz"
    if fp.exists():
        return

    days = pd.date_range(ym + "-01", periods=pd.Period(ym).days_in_month)
    days = days[(days >= PERIOD[0]) & (days <= PERIOD[1])]
    slots = [(d + pd.Timedelta(hours=h)).to_pydatetime() for d in days for h in HOURS]

    with ThreadPoolExecutor(16) as ex:      # 파일 탐색·다운로드 병렬
        found = [(s, f) for s, f in zip(slots, ex.map(find, slots)) if f]     # 영상 부재 시각 제외
        res = list(ex.map(lambda sf: fetch(sf[1][0], sf[1][1]), found))

    if not (KOREA / "grid.npz").exists():   # 위경도 격자는 처음 1회만 저장
        lon, lat = res[0][1].get_lonlats()
        np.savez(KOREA / "grid.npz", lon=shrink(lon), lat=shrink(lat))

    np.savez_compressed(fp, x=np.stack([img for img, _ in res]),
                        t=np.array([s for s, _ in found], "datetime64[m]"),
                        used_kst=np.array([t + dt.timedelta(hours=9) for _, (_, t, _) in found],
                                          "datetime64[m]"),
                        sat=np.array([f"H0{sat}" for _, (sat, _, _) in found]),
                        offset_min=np.array([off for _, (_, _, off) in found], np.float32))
    print(f"{ym}: {len(found)}장 / {len(slots)}칸")


if __name__ == "__main__":
    # 월별 영상 수집
    KOREA.mkdir(parents=True, exist_ok=True)
    for ym in pd.period_range(PERIOD[0][:7], PERIOD[1][:7], freq="M").strftime("%Y-%m"):
        extract_month(ym)

    # 저장 영상 목록. 위성 번호와 대체 영상 시각 확인용
    fr = []
    for fp in sorted(KOREA.glob("korea_*.npz")):
        with np.load(fp) as d:
            fr.append(pd.DataFrame({"datetime_kst": d["t"], "used_kst": d["used_kst"],
                                    "sat": d["sat"], "offset_min": d["offset_min"]}))

    CHECK.mkdir(parents=True, exist_ok=True)
    pd.concat(fr).sort_values("datetime_kst").to_csv(CHECK / "frames_saved.csv",
                                                     index=False, encoding="utf-8-sig")
