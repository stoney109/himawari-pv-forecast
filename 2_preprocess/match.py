# 영상·발전량·기상 관측 데이터 매칭
# 행: 발전소 × 날짜 × 영상 시각 05~19시
# 1. 발전소 주변 크롭: 발전소에서 가장 가까운 픽셀 중심 81×97 픽셀, 위도 약 ±1.0°·경도 약 ±1.15°
# 2. 밝기 요약: 발전소 중심 3×3 픽셀 평균 밝기, 41×49 픽셀 평균 밝기
# 3. 발전량: h시 자료 = h~h+1시 발전량. cf = kWh ÷ 설비 용량
# 4. ASOS(기상청 종관기상관측) 지점 선택 후 관측값 부착
# 출력:
# - data/crops/crop_{코드}.npy: (시각 26010, 81, 97) float16, 반사도 %
# - data/crops/crop_meta.csv: 발전소별 중심 픽셀 위치
# - data/crops/frame_index.csv: 크롭 배열 행 번호 idx ↔ 시각
# - data/check/hourly_all.csv: 시간별 통합 표

import sys, os, gc
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import KOREA, WEATHER, CROPS, CHECK, PERIOD, HOURS, PLANTS, STN_CAND, split_of

R, C = 40, 48                       # 발전소 주변 크롭 81×97 픽셀: 중심 픽셀에서 위아래 40·좌우 48픽셀
r2, c2 = 20, 24                     # b_half 평균 영역 41×49 픽셀: 크롭 중심에서 위아래 20·좌우 24픽셀
CROPS.mkdir(parents=True, exist_ok=True)

# 1. 크롭
g = np.load(KOREA / "grid.npz")     # 한반도 영상 픽셀별 위경도
lon, lat = g["lon"], g["lat"]
meta = []
for code, p in PLANTS.iterrows():
    # 경도 차 × cos(위도)로 보정한 거리², 단위 도²
    d2 = (lat - p.lat) ** 2 + ((lon - p.lon) * np.cos(np.radians(p.lat))) ** 2
    i, j = map(int, np.unravel_index(np.nanargmin(d2), d2.shape))      # 발전소에 가장 가까운 픽셀의 행·열 번호
    meta.append({"code": code, "file": f"crop_{code}.npy", "row": i, "col": j,
                 "pix_lat": round(float(lat[i, j]), 4),
                 "pix_lon": round(float(lon[i, j]), 4),
                 "dist_km": round(float(np.sqrt(d2[i, j])) * 111.2, 2),   # 1° ≈ 111.2km
                 "half_row": R, "half_col": C})

META = pd.DataFrame(meta)
META.to_csv(CROPS / "crop_meta.csv", index=False, encoding="utf-8-sig")

days = pd.date_range(*PERIOD)

# 크롭 배열의 시각: 1,734일 × 05~19시 정시 = 26,010
grid_t = pd.DatetimeIndex(np.add.outer(days.values, np.array(HOURS, "timedelta64[h]")).ravel())
N = len(grid_t)
slot = pd.Series(np.arange(N), index=grid_t)        # 시각 -> 크롭 배열 행 번호

# 메모리 절약용 memmap: 메모리 적재 없이 디스크 파일에 직접 기록
mm = {p.code: np.lib.format.open_memmap(str(CROPS / p.file) + ".part", mode="w+", dtype=np.float16,
                                        shape=(N, 2 * R + 1, 2 * C + 1)) for p in META.itertuples()}

for m in mm.values():   # 크롭 배열 전체를 NaN으로 초기화, 영상 없는 시각은 NaN으로 남음
    m[:] = np.nan

# 월별 영상 -> 5곳 크롭 배열에 기록
has = np.zeros(N, bool)
for fp in sorted(KOREA.glob("korea_*.npz")):
    with np.load(fp) as d:
        # x: 월별 영상, k: 영상 시각별 크롭 배열 행 번호
        x, k = d["x"], slot.reindex(pd.DatetimeIndex(d["t"])).to_numpy().astype(int)

    has[k] = True       # 영상이 있는 시각을 True로 표시
    for p in META.itertuples():
        mm[p.code][k] = x[:, p.row - R:p.row + R + 1, p.col - C:p.col + C + 1]

for m in mm.values():   # memmap에 쓴 값을 디스크 파일에 기록
    m.flush()           # 버퍼 비우기

del mm, m
gc.collect()

# 기록이 끝난 .part 파일을 최종 이름으로 변경 (미완성 파일과 구분)
for f in META.file:
    os.replace(str(CROPS / f) + ".part", CROPS / f)

# 크롭 행 번호표 frame_index: 시각, 구간, 영상 유무, 위성, 정시와의 차이(실제 영상 시각 − 정시)
saved = pd.read_csv(CHECK / "frames_saved.csv",
                    parse_dates=["datetime_kst"]).set_index("datetime_kst")
fi = pd.DataFrame({"idx": np.arange(N), "datetime_kst": grid_t,
                   "date": grid_t.normalize(), "hour": grid_t.hour,
                   "구간": split_of(grid_t.normalize()), "has_img": has,
                   "sat": saved.sat.reindex(grid_t).values,
                   "offset_min": saved.offset_min.reindex(grid_t).values})
fi.to_csv(CROPS / "frame_index.csv", index=False, encoding="utf-8-sig")

# 2·3. 밝기 요약과 발전량
gh = pd.read_csv(CHECK / "generation_hourly.csv", parse_dates=["end_kst"])
gh["start_kst"] = gh.end_kst - pd.Timedelta(hours=1)   # 원본 끝 시각 -> 시작 시각, 영상 h시와 발전 h~h+1시 정렬
stop = pd.read_csv(CHECK / "stop_days.csv", parse_dates=["date"])

# 발전소별 시간별 표: 영상 밝기 요약 + 발전량
rows = []
for p in META.itertuples():
    x = np.load(CROPS / p.file, mmap_mode="r")
    b3, bh = np.empty(N, np.float32), np.empty(N, np.float32)
    for s in range(0, N, 2000):                     # 메모리 절약용으로 2,000장씩 나눠 밝기 요약 계산
        v = np.asarray(x[s:s + 2000], dtype=np.float32)
        b3[s:s + 2000] = v[:, R - 1:R + 2, C - 1:C + 2].mean((1, 2))
        bh[s:s + 2000] = v[:, R - r2:R + r2 + 1, C - c2:C + c2 + 1].mean((1, 2))

    t = fi.copy()
    t.insert(0, "code", p.code)
    t["b3"], t["b_half"] = b3, bh
    t["kwh"] = gh[gh.code == p.code].set_index("start_kst").kwh.reindex(t.datetime_kst).values
    t["cf"] = t.kwh / PLANTS.cap_kw[p.code]         # kWh ÷ kW = 용량 1kW당 발전량
    t["stop_day"] = t.date.isin(stop[stop.code == p.code].date).values
    rows.append(t)

HM = pd.concat(rows, ignore_index=True)

# 4. ASOS 지점 선택: 후보 중 학습 구간 09~16시 일조와 발전량의 상관 최대 지점
# tm: 관측 시각. tm h시 일조 = h−1~h시 누적 -> 발전량 h~h+1시에는 tm h+1시 값
W = pd.read_csv(WEATHER / "asos_hourly.csv", low_memory=False, parse_dates=["tm"])
T = HM[(HM.구간 == "학습") & ~HM.stop_day & HM.hour.between(9, 16)].copy()
# zc: 발전소·월·시각별로 표준화한 발전량. 계절·시각 효과를 빼고 날씨 차이만 남김
T["zc"] = T.groupby(["code", T.date.dt.month, "hour"]).cf.transform(
    lambda s: (s - s.mean()) / s.std())
STN = {}                                            # 발전소 -> 선택 지점
for code, cands in STN_CAND.items():
    q = T[T.code == code]
    corr = {s: q.zc.corr(pd.Series(W[W.stnId == s].set_index("tm").ss
                                   .reindex(q.datetime_kst + pd.Timedelta(hours=1)).values,
                                   index=q.index))
            for s in cands}
    STN[code] = max(corr, key=corr.get)

print("선택 지점", STN)

# 관측값: tm = h시 값, h시까지 관측된 값만 입력
# ASOS API 원본 열
# - 구름: dc10Tca 전운량 0~10, dc10LmcsCa 중하층운량 0~10, lcsCh 최저운고
# - 일조·일사: ss 일조 시간 0~1, icsr 일사 MJ/m²
# - 강수·시정: rn 강수량 mm, vs 시정
# - 기온·습도: ta 기온 °C, td 이슬점 °C, hm 습도 %, pv 증기압 hPa, ts 지면온도 °C
# - 바람·기압: ws 풍속 m/s, wd 풍향 °, pa 현지기압 hPa, ps 해면기압 hPa
WX = ["dc10Tca", "dc10LmcsCa", "lcsCh", "ss", "icsr", "vs", "hm", "ta", "td",
      "pv", "ts", "ws", "wd", "pa", "ps", "rn"]
ALL = []
for code, s in sorted(STN.items()):                 # 발전소 코드순 행 정렬
    q = HM[HM.code == code].copy()
    q["stnId"] = s
    q[WX] = W[W.stnId == s].set_index("tm")[WX].reindex(q.datetime_kst).values
    ALL.append(q)

pd.concat(ALL, ignore_index=True).to_csv(CHECK / "hourly_all.csv", index=False,
                                         encoding="utf-8-sig")
