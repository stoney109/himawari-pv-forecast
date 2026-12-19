# 결과·결론 그림. 장표 그림 8~18번, 발전소 지도와 부록 그림
# 저장된 학습 결과 파일 + 4_analysis 결과만 사용 (새 학습·평가 없음)
# 입력:
# - data/result/track_3h/v3/results_3h.csv, by_hour_3h_test_trva.csv, hist_3h.csv: 3_model/train_3h 결과
# - data/result/track_daily/v5/preds_y_next_trva.csv: 3_model/train_nextday의 최종 모델 예측
# - data/result/track_combine/v1/sweep_k.csv, weights.json, six_h.csv, sweep_cum.csv, six_h_preds.csv:
#   3_model/combine_6h 결과
# - data/check/eval_contrib.csv, site_errors.csv, limits_fcst_err.csv, limits_bias.csv: 4_analysis 결과
# - data/korea/grid.npz, korea_2025-05.npz: 지도 배경의 위경도와 영상
# 출력:
# - figures/fig08~fig18_*.png: 장표 그림 8~18번
# - figures/fig_site_map.png: 결과 분석 지도
# - figures/extra_*.png: 부록 그림

import json
import numpy as np, pandas as pd
import matplotlib.patheffects as pe
from style import plt, new, save, hbars, SAT, FCST, OBS, FINAL, BASE, CMP, LG, GRAY
from common import CHECK, DATA, KOREA, PLANTS, nmae     # common.py 경로는 style.py에서 추가

R = DATA / "result"
ENS = "앙상블 NN+GBM"


def legend(ax, n):
    # 범례: 축 위 가운데, n열
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=n, columnspacing=1.6,
              handlelength=1.8)


# 그림 8·9. 3시간 예측. train_3h 최종 평가 출력
R3 = (pd.read_csv(R / "track_3h/v3/results_3h.csv")
      .query("구간 == '평가' and 학습 == '학습+검증'").set_index("모델")["nMAE %"])
hbars([("smart persistence", R3["스마트 지속"], BASE),
       ("발전 기록만", R3["NN 발전량만"], CMP),
       ("+ 기상 관측", R3["NN +날씨"], OBS),
       ("+ 위성 영상", R3["NN +영상"], SAT),
       ("전부", R3["NN 전부"], CMP),
       ("최종 앙상블", R3[ENS], FINAL)], "fig08_3h_inputs", 25,
      w=7.56, h=4.75, fs=17, bh=0.66, xlabel="nMAE %, 낮을수록 좋음", tight=True)

# 예측 시각별 nMAE. 행: 예측 시각, 열: 모델
hr = pd.read_csv(R / "track_3h/v3/by_hour_3h_test_trva.csv", index_col=0)

f, ax = new(8.26, 4.75, layout=None)
ax.axvspan(5.5, 7.5, color="#eeeeee", zorder=0)
ax.text(6.5, 39, "해 뜰 무렵", ha="center", color=GRAY, fontsize=14)
ax.plot(hr.index, hr["NN +날씨"], "s-", color=OBS, lw=2.5, ms=7)
ax.plot(hr.index, hr["NN +영상"], "o-", color=SAT, lw=3, ms=7)
ax.text(10, 17.6, "관측", fontsize=16, fontweight="bold", ha="center")        # 선 이름 직접 표시
ax.text(12, 8.6, "위성 영상", fontsize=16, fontweight="bold", ha="center")
ax.set(xticks=hr.index, ylim=(6.5, 41), xlabel="예측 시각, 시", ylabel="nMAE %")
save(f, "fig09_3h_hour", tight=True)


# 그림 10~15 글자 크기: 눈금·축·범례 16pt, 값 18pt
plt.rcParams.update({"font.size": 16, "axes.labelsize": 16, "legend.fontsize": 16})


# 그림 10·11. 다음 날 예측. train_nextday 최종 모델의 평가 예측
P = pd.read_csv(R / "track_daily/v5/preds_y_next_trva.csv").query("구간 == '평가'")
nm = lambda c: nmae(P.y, P[c])                                      # 예측 열 c의 평가 nMAE
C = pd.read_csv(CHECK / "eval_contrib.csv").set_index("비교")       # eval_nextday.py 입력별 기여도

# (표시 이름, 예측 열, 색), 왼쪽 -> 오른쪽
steps = [("persistence", "지속", BASE),
         ("발전 기록", "NN 발전량만", CMP),
         ("+ 단기예보", "NN +예보", FCST),
         ("+ LDAPS", "NN +예보·LDAPS", FCST),
         ("최종 앙상블", ENS, FINAL)]
v = [nm(c) for _, c, _ in steps]

f, ax = new()
for i, (x, (*_, c)) in enumerate(zip(v, steps)):
    ax.bar(i, x, 0.62, color=c)
    ax.text(i, x + 0.7, f"{x:.1f}", ha="center", va="bottom", fontsize=18, fontweight="bold")

# 예보 두 단계의 nMAE 감소량 화살표. 값은 eval_contrib.csv
for i, key in ((1, "NN 발전량만 → NN +예보"), (2, "NN +예보 → NN +예보·LDAPS")):
    y = v[i] + 6.4
    ax.annotate("", (i + 0.87, v[i + 1] + 4.6), (i + 0.87, y + 0.2),
                arrowprops=dict(arrowstyle="-|>", color=FCST, lw=2.4, mutation_scale=16))
    ax.plot([i + 0.13, i + 0.87], [y, y], color=FCST, lw=2.4, solid_capstyle="butt")
    ax.text(i + 0.5, y + 0.9, f"-{C.loc[key, '감소 %p']:.1f}%p", ha="center", va="bottom",
            fontsize=18, fontweight="bold")

ax.set(ylim=(0, 45), xlim=(-0.5, 4.5), yticks=[], ylabel="nMAE (%)")
ax.set_xticks(range(5), [n for n, *_ in steps], fontsize=15)
ax.tick_params(axis="x", length=0)
ax.spines["left"].set_visible(False)
save(f, "fig10_nextday_steps")

# 예보 유무에 따른 위성 영상·관측 추가 효과
f, ax = new(7.0, 3.0)
ax.axvline(0, color=GRAY, lw=1.2)

# 막대·값 색: 위 파랑, 아래 회색
for i, (key, c, tc) in enumerate((("NN 발전량만 → NN +영상", SAT, SAT),
                                  ("NN +예보·LDAPS → NN 전부", LG, GRAY))):
    r = C.loc[key]
    ax.barh(i, r["감소 %p"], 0.46, color=c)
    ax.plot([r["95% 하한"], r["95% 상한"]], [i, i], color=FINAL, lw=2)       # 95% 구간
    ax.text(r["95% 상한"] + 0.18, i,
            f"-{r['감소 %p']:.1f}%p" + ("" if r["판정"] == "유의" else "  유의하지 않음"),
            va="center", fontsize=20 if i == 0 else 18, fontweight="bold", color=tc)

ax.set(ylim=(1.5, -0.5), xlim=(-0.5, 8.2), xticks=[])
ax.set_yticks([0, 1], ["예보 미사용\n위성 영상 추가", "예보 사용\n영상·관측 추가"], fontsize=17)
ax.tick_params(axis="y", length=0)
ax.spines[["left", "bottom"]].set_visible(False)
save(f, "fig11_nextday_effect")


# 그림 12·13. 예측 시간별 위성 모델 vs 다음 날 모델. combine_6h 평가 출력
RC = R / "track_combine/v1"
k = pd.read_csv(RC / "sweep_k.csv").query("구간 == '평가'").set_index("k")   # 예측 시간 k별 nMAE

f, ax = new()
ax.axvline(3.5, color=GRAY, lw=1.4, ls="--")
ax.plot(k.index, k.S, "o-", color=SAT, lw=2.6, ms=7, label="위성 모델")
ax.plot(k.index, k.F, "s-", color=FCST, lw=2.6, ms=7, label="다음 날 모델")
ax.text(3.75, 5, "3~4시간", fontsize=18, fontweight="bold")
ax.set(xticks=k.index, xlim=(0.6, 12.4), ylim=(0, 48), yticks=[0, 10, 20, 30, 40],
       xlabel="예측 시간 (시간)", ylabel="nMAE (%)")
legend(ax, 2)
save(f, "fig12_crossover_error")

# 예측 시간 k별 위성 모델 가중치, 검증 구간에서 정한 값
w = (pd.Series(json.loads((RC / "weights.json").read_text(encoding="utf-8"))["w_k"])
     .rename(int).sort_index())

f, ax = new()
ax.axhline(0.5, color=GRAY, lw=1.2, ls="--")

# 분기: 3시간까지 위성 모델 가중치 1, 4시간부터 0
ax.plot([0.6, 3.5, 3.5, 12.4], [1, 1, 0, 0], color=FINAL, lw=2, label="분기 기준")
ax.plot(w.index, w.values, "o-", color=SAT, lw=2.6, ms=7, label="오차 최소 가중치")
ax.set(xticks=w.index, xlim=(0.6, 12.4), ylim=(-0.08, 1.08), yticks=[0, 0.5, 1],
       xlabel="예측 시간 (시간)", ylabel="위성 모델 가중치")
legend(ax, 2)
save(f, "fig13_crossover_weight")


# 그림 14·15. 6시간 예측
T6 = pd.read_csv(RC / "six_h.csv", index_col=0)["평가"]           # 방법별 6시간 nMAE
hbars([("smart persistence", T6["스마트 지속"], BASE),
       ("다음 날 모델", T6["다음 날 모델만"], FCST),
       ("3시간 모델 연장", T6["3시간 모델만"], SAT),
       ("6시간 직접 예측", T6["위성 6시간 직접"], SAT),
       ("분기 결합", T6["분기"], FINAL)], "fig14_6h_methods", 28.5)

c = pd.read_csv(RC / "sweep_cum.csv").query("구간 == '평가'").set_index("L")   # 구간 길이 L별 nMAE
L = int(c["차 %p"].idxmax())                                       # 분기 이득이 가장 큰 구간 길이

f, ax = new()
ax.plot(c.index, c.위성만, "o--", color=SAT, lw=2.2, ms=6, label="위성 모델")
ax.plot(c.index, c["다음 날만"], "s-", color=FCST, lw=2.2, ms=6, label="다음 날 모델")
ax.plot(c.index, c.분기, "o-", color=FINAL, lw=2.8, ms=6, label="분기 결합")
ax.annotate("", (L, c.분기[L] + 0.2), (L, min(c.위성만[L], c["다음 날만"][L])),
            arrowprops=dict(arrowstyle="-|>", color=FINAL, lw=2.2, mutation_scale=14))
ax.text(L, c.분기[L] - 0.7, f"-{c.loc[L, '차 %p']:.1f}%p", ha="center", va="top", fontsize=18,
        fontweight="bold")
ax.set(xticks=c.index, xlim=(0.6, 12.4), ylim=(9, 24), yticks=[10, 15, 20],
       xlabel="예측 구간 길이 (시간)", ylabel="nMAE (%)")
legend(ax, 3)
save(f, "fig15_6h_length")


# 결과 분석 페이지 지도: 3시간 최대 오차 발전소 파랑, 다음 날 최대 오차 발전소 주황
# 배경: 2025-05 12시 영상 중 평균 밝기 최저 장면
E = pd.read_csv(CHECK / "site_errors.csv", index_col=0)
col = {E["3시간"].idxmax(): SAT, E["다음 날"].idxmax(): FCST}
G, K = np.load(KOREA / "grid.npz"), np.load(KOREA / "korea_2025-05.npz")    # 위경도, 영상
noon = np.where(pd.DatetimeIndex(K["t"]).hour == 12)[0]                    # 12시 영상의 배열 위치
img = K["x"][noon[np.argmin([np.nanmean(K["x"][i].astype(np.float32))
                             for i in noon])]].astype(np.float32)

f = plt.figure(figsize=(5.4, 5.4))
ax = f.add_axes([0, 0, 1, 1])
ax.pcolormesh(G["lon"], G["lat"], img, cmap="gray", vmin=0, vmax=42, shading="auto",
              rasterized=True)
# 경도 폭 = 위도 폭 4.2° ÷ cos 36.3°, 가로세로 같은 거리
ax.set(xlim=(125.3, 125.3 + 4.2 / np.cos(np.deg2rad(36.3))), ylim=(34.2, 38.4))
ax.axis("off")
NAME = {"IS": "인천", "YR": "영월", "SC": "삼척", "BY": "부산", "HC": "화촌"}

for code, r in PLANTS.iterrows():                      # 강조 발전소 큰 점, 나머지 회색 작은 점
    ax.plot(r.lon, r.lat, "o", color=col.get(code, "#9a9a9a"), ms=17 if code in col else 13,
            mec="white", mew=2.4)
    ax.annotate(NAME[code], (r.lon, r.lat), xytext=(0, 15), textcoords="offset points",
                ha="center", va="bottom", color="white", fontsize=17, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=3, foreground=FINAL)])

save(f, "fig_site_map")


# 그림 16~18. 한계
# 16: LDAPS 일사 예보 절대오차 3등분별 다음 날 nMAE
Q = pd.read_csv(CHECK / "limits_fcst_err.csv")
g = (Q.groupby(pd.qcut(Q.ferr.abs(), 3, labels=["작음", "중간", "큼"]), observed=True)
      .apply(lambda q: nmae(q.y, q[ENS]), include_groups=False))

f, ax = new(5.0, 2.9)
for i, (n, x) in enumerate(g.items()):
    ax.bar(i, x, 0.6, color=FCST if n == "큼" else CMP)
    ax.text(i, x + 0.6, f"{x:.1f}", ha="center", va="bottom", fontsize=17, fontweight="bold")

ax.set(ylim=(0, 30), xlim=(-0.6, 2.6), yticks=[])
ax.set_xlabel("LDAPS 일사량 예보 오차", fontsize=15)
ax.set_ylabel("nMAE (%)", fontsize=15)
ax.set_xticks(range(3), g.index, fontsize=15)
ax.tick_params(axis="x", length=0)
ax.spines["left"].set_visible(False)
save(f, "fig16_lim_fcst")

# 17: 해 뜰 무렵 3시간 예측, 기상 관측 vs 위성 영상
f, ax = new(5.0, 2.9)
for i, h in enumerate((6, 7, 8)):
    for dx, m, c, lab in ((-0.2, "NN +날씨", OBS, "+ 기상 관측"), (0.2, "NN +영상", SAT, "+ 위성 영상")):
        ax.bar(i + dx, hr.loc[h, m], 0.37, color=c, label=lab if i == 0 else None)
        ax.text(i + dx, hr.loc[h, m] + 0.8, f"{hr.loc[h, m]:.1f}",
                ha="center", va="bottom", fontsize=14, fontweight="bold")

ax.set(ylim=(0, 43), xlim=(-0.6, 2.6), yticks=[])
ax.set_xlabel("예측 시각", fontsize=15)
ax.set_ylabel("nMAE (%)", fontsize=15)
ax.set_xticks(range(3), ["06시", "07시", "08시"], fontsize=15)
ax.tick_params(axis="x", length=0)
ax.spines["left"].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=14, handlelength=1.2,
          columnspacing=1.4)
save(f, "fig17_lim_dawn")

# 18: 실제 발전량 5분위별 평균 오차
T = pd.read_csv(CHECK / "limits_bias.csv")

f, ax = new(5.0, 2.9)
for i, x in enumerate(T.편향):                                      # 양수 과대, 음수 과소 예측
    ax.bar(i, x, 0.6, color=FINAL if i in (0, 4) else CMP)
    ax.text(i, x + (0.03 if x > 0 else -0.03), f"{x:+.2f}".replace("-", "–"), ha="center",
            va="bottom" if x > 0 else "top", fontsize=15, fontweight="bold")    # 음수 부호: en dash

ax.axhline(0, color="#777", lw=1)
ax.set(ylim=(-0.62, 0.62), xlim=(-0.6, 4.6), yticks=[])
ax.set_xlabel("실제 발전량 구간", fontsize=15)
ax.set_ylabel("평균 오차 (kWh/kW)", fontsize=15)
ax.set_xticks(range(5), ["하위\n20%", "", "", "", "상위\n20%"], fontsize=15)
ax.tick_params(axis="x", length=0)
ax.spines[["left", "bottom"]].set_visible(False)
save(f, "fig18_lim_bias")


# 부록. 3시간 NN 학습 곡선, seed 1 (점: 검증 오차 최저 epoch)
hs = pd.read_csv(R / "track_3h/v3/hist_3h.csv").query("seed == 1")

f, ax = new(9.2, 5.0)
for m, lab, c in (("NN 발전량만", "발전 기록만", CMP), ("NN +날씨", "+ 기상 관측", OBS),
                  ("NN +영상", "+ 위성 영상", SAT), ("NN 전부", "전부", FINAL)):
    t = hs[hs.모델 == m]
    b = t["검증 MAE"].idxmin()
    ax.plot(t.에폭, t["검증 MAE"], color=c, lw=2.5, label=lab)
    ax.scatter(t.에폭[b], t["검증 MAE"][b], color=c, s=80, zorder=3)

ax.set(ylim=(0.13, 0.21), xlabel="epoch", ylabel="검증 MAE, kWh/kW")
legend(ax, 4)
save(f, "extra_learning_curve_3h")

# 부록. 평가 구간 예측값 vs 실제값. 대각선에 가까울수록 정확
s6 = pd.read_csv(RC / "six_h_preds.csv", usecols=["y", "분기", "구간"]).query("구간 == '평가'")

f, axs = new(10, 4.8, ncols=2)
for ax, y, p, title, lim in (
        (axs[0], P.y, P[ENS], f"다음 날 총량, 최종 앙상블 nMAE {nm(ENS):.1f}%", 7),
        (axs[1], s6.y, s6.분기, f"6시간 시간별, 분기 결합 nMAE {nmae(s6.y, s6.분기):.1f}%", 1)):
    ax.hexbin(y, p, gridsize=40, bins="log", mincnt=1, cmap="Greys", linewidths=0,
              extent=(0, lim, 0, lim))
    ax.plot([0, lim], [0, lim], color=FCST, lw=1.5)
    ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal",
           xlabel="실제, kWh/kW", ylabel="예측, kWh/kW")
    ax.set_title(title, fontsize=14)

save(f, "extra_pred_vs_actual")
