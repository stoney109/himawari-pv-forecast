# 데이터 탐색(EDA)·전처리 그림. 장표 그림 2~7번과 부록 그림
# 입력:
# - data/check/hourly_all.csv: 2_preprocess/match.py의 시간별 통합 표
# - data/track_daily/samples.csv: 2_preprocess/daily.py의 다음 날 모델 표본 표
# - data/crops/crop_SC.npy: 삼척 주변 크롭 영상
# - data/check/var_select_val.csv: 4_analysis/var_select.py 결과
# - data/check/h8_h9_pairs.csv: 2_preprocess/h8_h9_ratio.py 결과
# 출력:
# - figures/fig02~fig07_*.png: 장표 그림 2~7번
# - figures/extra_h8_h9.png: 부록 그림

import numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from style import plt, new, save, SAT, FCST, FINAL, CMP, LG, GRAY
from common import CHECK, CROPS, DATA, H8_SCALE     # common.py 경로는 style.py에서 추가

# 시간별 통합 표
# idx: 크롭 영상 행 번호, b3: 발전소 중심 3×3 픽셀 평균 밝기, cf: 설비 용량 1kW당 발전량
# ss: 일조, stop_day: 종일 발전 0인 정지일
H = pd.read_csv(CHECK / "hourly_all.csv", parse_dates=["date"],
                usecols=["code", "idx", "date", "hour", "sat", "b3", "cf", "ss", "has_img",
                         "stop_day"])

# 다음 날 모델 표본 표. 발전소·날짜당 1행
S = pd.read_csv(DATA / "track_daily/samples.csv", parse_dates=["date"],
                usecols=["code", "date", "구간", "y_today", "y_next", "ld_sum", "suspect"])


# 그림 2. 월별 일 발전량 분포 (같은 달 내의 편차 확인)
d = H[~H.stop_day].groupby(["code", "date"]).cf.sum().reset_index()   # 정지일 제외 하루 발전량
d["m"] = d.date.dt.month

f, ax = new(7.8, 4.4, layout=None)
bp = ax.boxplot([d[d.m == m].cf for m in range(1, 13)], widths=0.62, whis=(5, 95),
                showfliers=False, patch_artist=True,
                medianprops=dict(color=SAT, lw=3),
                whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY),
                boxprops=dict(facecolor="white", edgecolor=GRAY, lw=1.3))
bp["boxes"][3].set(facecolor="#dfe7fe", edgecolor=SAT)                # 편차가 가장 컸던 4월 상자 강조
a = d[d.m == 4].cf
ax.annotate(f"4월 5~95% 범위\n: {a.quantile(.05):.1f}~{a.quantile(.95):.1f}",
            (4.3, a.quantile(.95)), xytext=(6.6, 6.95),
            color=SAT, fontsize=17, fontweight="bold", va="top",
            arrowprops=dict(arrowstyle="-", color=SAT, lw=1.5))
ax.set_xticks(range(1, 13), [f"{m}월" for m in range(1, 13)])
ax.set(ylim=(0, 7.2), ylabel="하루 발전량, kWh/kW")
save(f, "fig02_month_daily", tight=True)


# 그림 3. 삼척 4~5월 중 일 발전량 최대·최소일의 12시 영상 (발전소 위치에 + 모양 표시)
s = S[(S.code == "SC") & S.date.dt.month.isin([4, 5]) & S.y_today.notna()]
X = np.load(CROPS / "crop_SC.npy", mmap_mode="r")

for tag, day in (("clear", s.loc[s.y_today.idxmax(), "date"]),
                 ("cloudy", s.loc[s.y_today.idxmin(), "date"])):
    r = H[(H.code == "SC") & (H.date == day) & (H.hour == 12)].iloc[0]   # 12시 영상 행

    f, ax = plt.subplots(figsize=(3.88, 3.24))
    ax.imshow(np.asarray(X[int(r.idx)], np.float32), cmap="gray", vmin=0, vmax=50)
    # 81×97 크롭의 중심 픽셀 (행 40, 열 48) = 발전소 위치
    ax.plot(48, 40, "+", color=SAT, ms=22, mew=3.5)
    ax.axis("off")
    f.subplots_adjust(0, 0, 1, 1)
    save(f, f"fig03_sat_{tag}")
    print(tag, day.date(), "하루 발전량", round(s.loc[s.date == day, "y_today"].iloc[0], 1))


# 그림 4. 위성 밝기와 같은 시각 발전량, 10~14시. 8호 영상은 9호 기준으로 보정
h = H[H.hour.between(10, 14) & H.has_img & H.cf.notna() & ~H.stop_day].copy()
h["b"] = np.where(h.sat == "H08", h.b3 * H8_SCALE, h.b3)

f, ax = new(6.6, 4.7, layout=None)
# 색: 구간별 표본 수, 로그 눈금
ax.hexbin(h.b, h.cf, gridsize=48, bins="log", mincnt=1, linewidths=0,
          cmap=LinearSegmentedColormap.from_list("b", ["#e8eeff", SAT, "#1a3a99"]))
ax.set(xlim=(0, 95), ylim=(0, 1),
       xlabel="발전소 자리 위성 밝기, 반사도 %", ylabel="같은 시각 발전량, kWh/kW")
save(f, "fig04_sat_vs_gen", tight=True)
print("Pearson", round(h.b.corr(h.cf), 2))


# 그림 5. 전날 LDAPS 일사량 예보와 다음 날 발전량, 학습 구간
q = S[(S.구간 == "학습") & S.y_next.notna() & S.ld_sum.notna()]

f, ax = new(6.6, 4.7, layout=None)
ax.hexbin(q.ld_sum / 1000, q.y_next, gridsize=36, bins="log", mincnt=1, linewidths=0,   # Wh/m² -> kWh/m²
          cmap=LinearSegmentedColormap.from_list("o", ["#fdeee2", FCST, "#7a3205"]))
ax.set(ylim=(0, 7.2),
       xlabel="전날 예보한 다음 날 일사량 합, kWh/m²", ylabel="다음 날 실제 발전량, kWh/kW")
save(f, "fig05_ldaps_vs_next", tight=True)
print("Spearman", round(q.ld_sum.corr(q.y_next, method="spearman"), 2))


# 그림 6. 맑은 날씨에도 발전량 0인 의심일. 삼척 2023-04-28 정상, 04-30 의심일
H["ss_same"] = H.groupby(["code", "date"]).ss.shift(-1)      # ASOS 일조는 직전 1시간 값 -> h~h+1시 일조
D = {k: H[(H.code == "SC") & (H.date == k) & H.hour.between(6, 18)].set_index("hour")   # 날짜별 06~18시 행
     for k in ("2023-04-28", "2023-04-30")}

# 위: 발전량, 아래: 일조
f, (ax, sx) = plt.subplots(2, 1, figsize=(7.4, 5.0), sharex=True, height_ratios=[5, 1],
                           layout="constrained")
ax.axvspan(10.5, 14.5, color="#efefef", lw=0)                          # 11~14시 음영
ax.plot(D["2023-04-28"].cf, "o-", color=LG, lw=2.5, ms=7)
ax.plot(D["2023-04-30"].cf, "s-", color=FINAL, lw=2.5, ms=7)
ax.text(14.75, 0.73, "4월 28일 정상", color=GRAY, fontsize=17, fontweight="bold")
ax.text(12.6, 0.2, "4월 30일 의심일\n11~14시 발전량 0", fontsize=15, fontweight="bold", ha="center")
ax.set(ylim=(-0.03, 0.9), xlim=(5.4, 18.6), yticks=[0, 0.2, 0.4, 0.6, 0.8])
ax.set_ylabel("발전량 ÷ 설비 용량", fontsize=16)
ax.tick_params(axis="x", length=0, labelbottom=False)

for y, k in ((1, "2023-04-28"), (0, "2023-04-30")):                # 색 농도: 일조 시간
    for hr, v in D[k].ss_same.fillna(0).items():
        sx.barh(y, 0.92, left=hr - 0.46, height=0.8, color=SAT, alpha=0.08 + 0.92 * v, lw=0)

sx.set(yticks=[1, 0], yticklabels=["28일 일조", "30일 일조"], xticks=range(6, 19, 2),
       ylim=(-0.5, 1.5), xlabel="시각, 색이 진할수록 일조 시간이 김")
sx.tick_params(length=0)
sx.spines[:].set_visible(False)
save(f, "fig06_suspect_day")


# 그림 7. 입력별 검증 nMAE 감소와 95% 구간. 구간 0 초과 시 채택
rows = ["LDAPS 일사량", "단기예보", "위성 영상 + 기상 관측", "적설", "기압 변화", "2·3일 전 총량"]
label = {"위성 영상 + 기상 관측": "위성 영상\n+ 기상 관측", "2·3일 전 총량": "2·3일 전\n총발전량"}
T = pd.read_csv(CHECK / "var_select_val.csv").set_index("입력").loc[rows]

f, ax = new(7.4, 5.0)
ax.axhspan(2.5, 5.6, color="#f3f3f3", lw=0)                            # 제외 입력 영역
ax.axvline(0, color=GRAY, lw=1.2, ls="--")

# 점: 감소량, 선: 95% 구간. 하한 0 초과 시 파랑 원, 그 외 회색 사각
for i, (n, r) in enumerate(T.iterrows()):
    c, m = (SAT, "o") if r.하 > 0 else (LG, "s")
    ax.plot([r.하, r.상], [i, i], color=c, lw=3, solid_capstyle="round")
    ax.plot(r["감소 %p"], i, m, color=c, ms=11)
    ax.text(r.상 + 0.1, i, f"{r['감소 %p']:.2f}%p", va="center", fontsize=16, fontweight="bold",
            color=FINAL if r.하 > 0 else GRAY)

ax.text(3.72, 2.18, "채택: 95% 구간이 0 초과", ha="right", va="center", fontsize=15,
        fontweight="bold", color=SAT)
ax.text(3.72, 5.2, "제외: 95% 구간이 0 포함", ha="right", va="center", fontsize=15,
        fontweight="bold", color=GRAY)

# y축 반전, 첫 입력이 맨 위
ax.set(ylim=(5.6, -0.6), xlim=(-0.35, 3.8), yticks=range(6), xticks=[0, 1, 2, 3],
       xlabel="입력 사용에 따른 nMAE 감소, %p")
ax.set_yticklabels([label.get(n, n) for n in rows])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(f, "fig07_var_select")


# 부록. 히마와리 8호·9호가 같은 시각에 찍은 영상의 밝기 비율, 37개 시각
p = pd.read_csv(CHECK / "h8_h9_pairs.csv")

f, ax = new(6.0, 3.3)
ax.axhline(1.0, color=CMP, lw=1.5, ls="--")
ax.axhline(H8_SCALE, color=SAT, lw=2.5)
ax.text(len(p) - 1, H8_SCALE - 0.016, f"보정값 {H8_SCALE}",
        ha="right", color=SAT, fontsize=14, fontweight="bold")
ax.scatter(range(len(p)), p.ratio_all_median, color=FINAL, s=30, zorder=3)   # 시각마다 픽셀 밝기 비율의 중앙값
ax.set(ylim=(0.90, 1.02), xticks=[],
       xlabel=f"같은 시각 두 위성 영상 {len(p)}쌍", ylabel="9호 밝기 ÷ 8호 밝기")
save(f, "extra_h8_h9")
