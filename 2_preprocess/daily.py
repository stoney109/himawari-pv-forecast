# 다음 날 총 발전량 예측용 표본 생성
# 행: 발전소 × 날짜 D
# 정답 y_next: D+1일 05~20시 발전량 합 ÷ 설비 용량
# 모델 입력: 발전량·관측·영상(~D일 20시)
# 예보 자료: D일 17시 발표 단기예보, D일 09시 실행 LDAPS(기상청 국지 수치예보 모델)
# 출력:
# - data/track_daily/samples.csv: 표본 표
# - data/track_daily/img_local_{코드}.npy: 발전소 주변 영상 (날짜, 시각 15, 41, 49)
# - data/track_daily/img_wide.npy: 한반도 축소 영상 (날짜, 시각 15, 35, 48)
# - data/track_daily/img_mask.npy: 영상 유무 (날짜, 시각 15)
# - data/track_daily/norm_stats.json: 학습 구간 정규화 통계

import sys, json, gc
from pathlib import Path
import numpy as np, pandas as pd, pvlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import DATA, KOREA, CROPS, WEATHER, SPLITS, HOURS, H8_SCALE, PLANTS, load_hourly

OUT = DATA / "track_daily"
OUT.mkdir(exist_ok=True)
N_SLOT = len(HOURS)
HM = load_hourly()                                                  # 시간별 통합 표 (match.py 출력, 관측 결측 보완)
CODES = list(pd.read_csv(CROPS / "crop_meta.csv").code)
DATES = pd.DatetimeIndex(sorted(HM.date.unique()))
D = len(DATES)
first = HM[HM.code == CODES[0]]                                     # 영상 시각·위성은 5곳 공통
SAT8 = (first.sat == "H08").values.reshape(D, N_SLOT)               # 날짜 × 시각별 8호 여부
MASK = first.has_img.values.reshape(D, N_SLOT)

# 당일 총량 y_today: 05~20시 발전량 합, 15시간이 모두 있는 날만 (정지일 제외)
cf = HM.pivot_table(index=["code", "date"], columns="hour", values="cf", dropna=False)
stop = HM.groupby(["code", "date"]).stop_day.first()
S = pd.DataFrame({"y_today": cf.sum(axis=1, min_count=N_SLOT).where(~stop)}).reset_index()

# 데이터 구간 구분
S["구간"] = None
for k, (a, b) in SPLITS.items():
    S.loc[(S.date >= a) & (S.date <= b), "구간"] = k

g = S.groupby("code", group_keys=False)
S["y_next"] = g.y_today.shift(-1)                                   # 정답: 다음 날 총량
S["lag1_total"] = g.y_today.shift(1)                               # 전날 총량
S["mean7_total"] = g.y_today.apply(                                 # 직전 7일 평균 (4일 이상 있을 때만)
    lambda s: s.shift(1).rolling(7, min_periods=4).mean())
doy = 2 * np.pi * (S.date.dt.day_of_year - 1) / 365.25
S["doy_sin"], S["doy_cos"] = np.sin(doy), np.cos(doy)               # 계절: 연중 날짜 sin·cos 변환

# 관측 입력: 기온·이슬점·비는 하루 값, 전운량 tca·일조 ss·습도 hm은 05~19시 시각별 열
# rain_day: 하루 강수량 합 0 초과 시 1
day_wx = HM.groupby(["code", "date"]).agg(ta_day=("ta", "mean"), td_day=("td", "mean"),
                                          rain_day=("rn", lambda s: float(s.fillna(0).sum() > 0)),
                                          wx_filled=("wx_filled", "sum"),   # 보완한 관측 결측 수·영상 수(점검용)
                                          n_img=("has_img", "sum")).reset_index()
S = S.merge(day_wx, on=["code", "date"])

for v, name in [("dc10Tca", "tca"), ("ss", "ss"), ("hm", "hm")]:
    w = HM.pivot_table(index=["code", "date"], columns="hour", values=v, dropna=False)
    w.columns = [f"{name}{h:02d}" for h in w.columns]
    S = S.merge(w.reset_index(), on=["code", "date"])

S["img_row"] = S.date.map(                                          # 영상 배열의 날짜 행 번호
    pd.Series(np.arange(D), index=DATES))

# 영상 밝기 입력: 중심 3×3·41×49 평균 밝기에 8호 보정 -> bs·bh 시각별 열
for v, src in (("bs", "b3"), ("bh", "b_half")):
    HM[v] = np.where(HM.sat == "H08", HM[src] * H8_SCALE, HM[src])
    w = HM.pivot_table(index=["code", "date"], columns="hour", values=v, dropna=False)
    w.columns = [f"{v}{h:02d}" for h in w.columns]
    S = S.merge(w.reset_index(), on=["code", "date"])

# 출력제어·고장 의심일: 10~15시 중 맑은데(일조 0.5 이상) 발전 0인 시간이 2시간 이상
# 학습 제외 여부: 3_model/train_nextday에서 결정
HM["ss_same"] = HM.groupby(["code", "date"]).ss.shift(-1)          # 발전량과 같은 1시간 구간의 일조
ab = HM[HM.hour.between(10, 14)]
bad = ((ab.cf == 0) & (ab.ss_same >= 0.5) &
       ~ab.stop_day).groupby([ab.code, ab.date]).sum().rename("bad_hours")
S = S.join(bad, on=["code", "date"])
S["suspect"] = S.bad_hours >= 2

# 주변 지역 관측: 9개 지점의 15~19시 전운량·습도 평균, 12~19시 일조 합
W = pd.read_csv(WEATHER / "asos_hourly.csv", parse_dates=["tm"], low_memory=False)
W["date"], W["hour"] = W.tm.dt.normalize(), W.tm.dt.hour
reg = (W[W.hour.between(15, 19)].groupby(["stnId", "date"])
       .agg(tca=("dc10Tca", "mean"), hm=("hm", "mean"))
       .join(W[W.hour.between(13, 19)].groupby(["stnId", "date"]).ss.sum().rename("ss")).unstack(0))
reg.columns = [f"reg_{a}_{b}" for a, b in reg.columns]              # ex. reg_tca_112 = 112번 지점 전운량
S = S.join(reg, on="date")                                          # 5곳 모두 같은 값

# 발전소 주변 영상: 크롭 81×97의 가운데 41×49, 8호 보정 후 저장
R0, C0, r, c = 40, 48, 20, 24                                       # 크롭 중심 (40, 48)에서 위아래 20·좌우 24픽셀
# 8호 보정 배율: 8호 시각 0.944, 9호 시각 1.0
scale = np.where(SAT8, H8_SCALE, 1.0).astype(np.float32)[:, :, None, None]

for code in CODES:
    x = np.load(CROPS / f"crop_{code}.npy", mmap_mode="r")
    v = np.asarray(x[:, R0 - r:R0 + r + 1, C0 - c:C0 + c + 1],
                   dtype=np.float32).reshape(D, N_SLOT, 2 * r + 1, 2 * c + 1)
    np.save(OUT / f"img_local_{code}.npy", (v * scale).astype(np.float16))
    del x, v
    gc.collect()

np.save(OUT / "img_mask.npy", MASK)

# 한반도 영상 축소: 가로세로 8픽셀씩 묶어 평균, 281×384 -> 35×48
slot = pd.Series(np.arange(D * N_SLOT), index=pd.DatetimeIndex(first.datetime_kst))   # 시각 -> 행 번호
wide = np.full((D * N_SLOT, 35, 48), np.nan, np.float32)            # 영상 없는 시각은 NaN
for fp in sorted(KOREA.glob("korea_*.npz")):
    with np.load(fp) as d:
        x, t = d["x"], pd.DatetimeIndex(d["t"])

    # 281은 8로 나누어떨어지지 X -> 맨 아래 픽셀 1행 제외
    wide[slot.reindex(t).values.astype(int)] = (x[:, :280].astype(np.float32)
                                                .reshape(len(x), 35, 8, 48, 8).mean((2, 4)))

wide = wide.reshape(D, N_SLOT, 35, 48) * scale
np.save(OUT / "img_wide.npy", wide.astype(np.float16))

# 한반도 5×6 구역 밝기 (17~19시), 다음 날 구름 이동 정보용
# 열 이름 gw{시각}_{구역 0~29}
with np.errstate(all="ignore"):
    # 17~19시, 구역당 7×8픽셀 평균
    gw = np.nanmean(wide[:, 12:15].reshape(D, 3, 5, 7, 6, 8), axis=(3, 5)).reshape(D, 90)

S = S.join(pd.DataFrame(gw, columns=[f"gw{h}_{k}" for h in (17, 18, 19) for k in range(30)]),
           on="img_row")

# 단기예보: D일 17시 발표, D+1일 예보. SKY 하늘상태, POP 강수확률, PTY 강수형태, REH 습도
# 값: 주변 3×3 격자점 평균. 강수형태만 중심 격자점의 비 유무 0·1 (코드라서 평균 불가)
# 2021-06-28 이전 (구)예보: 다음 날 예보로 받은 값이 실제로는 모레 날씨와 일치
FC = pd.read_csv(WEATHER / "fcst_points.csv", dtype={"tmfc": str, "tmef": str})
FC["date"] = pd.to_datetime(FC.tmfc.str[:8])                        # 발표일 = 표본 날짜 D
FC["hour"] = FC.tmef.str[8:10].astype(int)                          # 예보 대상 시각
FC["old"] = FC.date < "2021-06-28"
FC.loc[FC.old, "date"] += pd.Timedelta(days=1)                      # (구)예보는 하루 뒤 표본과 매칭
FC = FC[~(FC.old & (FC["var"] == "REH"))]                           # (구)예보 습도 제외
FC = FC[~(FC.old & FC.date.isin(FC.loc[~FC.old, "date"]))]          # 새 예보와 겹치는 날은 새 예보 우선
FC["val"] = np.where(FC["var"] == "PTY", (FC.center > 0).astype(float).where(FC.center.notna()),
                     FC.mean3)
F = FC.set_index(["code", "date", "var", "hour"]).val.unstack(["var", "hour"])
F.columns = [f"f_{v.lower()}{h:02d}" for v, h in F.columns]         # ex. f_sky06 = 다음 날 06시 하늘상태
F = F[sorted(F.columns)]
sky = [c for c in F if c.startswith("f_sky")]
F["f_sky_mean"] = F[sky].mean(axis=1).where(F[sky].notna().all(axis=1))   # 5개 시각 모두 있을 때만

# f_old: (구)예보 발표인 경우 1, 그 외 0
F["f_old"] = F.index.get_level_values("date").isin(FC.loc[FC.old, "date"]).astype(float)
S = S.join(F, on=["code", "date"])
fcols = [c for c in F if c != "f_old"]
S["f_old"] = S.f_old.fillna(0)

S["f_miss"] = S[fcols].isna().all(axis=1).astype(float)             # 예보 전부 결측 표시 (2023-06-24~30 기간은 기상청 값 없음)

# LDAPS 일사 예보 (W/m²): D일 09시 실행, D+1일 05~20시
# 밤 일사는 0으로 수정 (8~4월 예보 중 해가 진 뒤에도 10~60 W/m² 값이 들어 있는 경우)
# 태양 위치는 밤 판정에만 사용(입력에서 제외)
LD = pd.read_csv(WEATHER / "ldaps_points.csv", dtype={"tmfc": str, "tmef": str})
t = pd.to_datetime(LD.tmef, format="%Y%m%d%H").dt.tz_localize("UTC")      # 1시간 평균 구간의 끝 시각 (UTC)
night = np.zeros(len(LD), bool)
for code, i in LD.groupby("code").groups.items():
    # 밤 판정: 1시간 구간의 시작과 끝 모두 해가 지평선 아래
    el = [pvlib.solarposition.get_solarposition(pd.DatetimeIndex(t[i] - pd.Timedelta(hours=k)),
                                                PLANTS.lat[code], PLANTS.lon[code]).elevation.values
          for k in (0, 1)]
    night[LD.index.get_indexer(i)] = (el[0] < 0) & (el[1] < 0)

LD.loc[night, "swdn"] = 0.0
LD["date"] = pd.to_datetime(LD.tmfc.str[:8])                        # 실행일 = 표본 날짜 D
LD["hour"] = t.dt.tz_convert("Asia/Seoul").dt.hour                  # 구간 끝 시각 (KST)
L = LD.pivot_table("swdn", ["code", "date"], "hour")
L.columns = [f"ld_sw{h:02d}" for h in L.columns]                    # ld_sw{h}: (h−1)~h시 평균 일사
L["ld_sum"] = L.sum(axis=1).where(L.notna().all(axis=1))            # 16시간 모두 있을 때만
S = S.join(L, on=["code", "date"])
S.to_csv(OUT / "samples.csv", index=False, encoding="utf-8-sig")
print(f"표본 {len(S):,}행 × {S.shape[1]}열, 다음 날 정답 {S.y_next.notna().sum():,}")

# 정규화 통계: 학습 구간 평균·표준편차
tr_rows = np.isin(DATES, S[S.구간 == "학습"].date.unique())          # 학습 구간 날짜 여부
loc_px = np.concatenate([
    np.load(OUT / f"img_local_{c}.npy", mmap_mode="r")[tr_rows][:, :, ::2, ::2].ravel()
    for c in CODES])
loc_px = loc_px[np.isfinite(loc_px)].astype(np.float64)
wd_px = np.asarray(np.load(OUT / "img_wide.npy", mmap_mode="r")[tr_rows], np.float64).ravel()
wd_px = wd_px[np.isfinite(wd_px)]
trS = S[S.구간 == "학습"]

# 정규화할 표 열: 시각별 전운량·일조·습도, 일 평균 기온·이슬점, 전날·직전 7일 총량
tab = [c for c in S.columns
       if c[:3] in ("tca", "hm0", "hm1") or c[:2] == "ss"
       or c in ("ta_day", "td_day", "lag1_total", "mean7_total")]
stats = {"img_local": {"mean": round(float(loc_px.mean()), 4),
                       "std": round(float(loc_px.std()), 4)},
         "img_wide": {"mean": round(float(wd_px.mean()), 4), "std": round(float(wd_px.std()), 4)},
         "h8_scale": H8_SCALE, "computed_on": "학습 2021-06-01~2024-02-29, 8호 보정 후",
         "tabular": {c: {"mean": round(float(trS[c].mean()), 4),
                         "std": round(float(trS[c].std()), 4)}
                     for c in tab}}
json.dump(stats, open(OUT / "norm_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
