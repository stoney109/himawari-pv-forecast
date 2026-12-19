# 그림 공통 색·글꼴·저장 함수 (디자인 시스템 + 공통 사용 함수 저장 파일)
# data_figures.py, result_figures.py 공용
# 출력:
# - figures/{name}.png: save()로 저장한 그림

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 상위 폴더 common.py 불러오기용

OUT = Path("figures")                                           # 실행 위치 기준 저장 폴더
OUT.mkdir(exist_ok=True)

# 입력 종류별 고정 색. 색약 대비용으로 선 그래프는 표식 모양도 구분
SAT, FCST, OBS = "#4478fb", "#d9681a", "#1b8a6b"           # 위성, 예보·다음 날 모델, 기상 관측
FINAL, BASE, CMP = "#212121", "#cfcfcf", "#8f8f8f"         # 최종·분기 결합, baseline, 기타 비교 대상
LG, GRAY = "#9a9a9a", "#545454"                            # 연회색 표식, 축·보조 글자

plt.rcParams.update({
    "font.family": ["Pretendard", "Malgun Gothic"],    # 장표 글꼴. 미설치 시 맑은 고딕
    "axes.unicode_minus": False,
    "font.size": 15,
    "axes.labelsize": 15,
    "axes.labelcolor": GRAY,
    "axes.edgecolor": GRAY,
    "text.color": FINAL,
    "xtick.color": FINAL,
    "ytick.color": FINAL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 100,
})


def new(w=7.9, h=4.2, layout="constrained", **kw):
    # 그림 생성. w·h 단위: inch, 100px = 1inch. layout=None: save(tight=True)로 여백 맞춤
    # kw: ncols 등 subplots 인자. return: (figure, axes)
    return plt.subplots(figsize=(w, h), layout=layout, **kw)


def save(f, name, tight=False):
    # figures/{name}.png로 200 dpi 저장 후 그림 닫기. tight: 저장 전 여백 맞춤
    if tight:
        f.tight_layout()
    f.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(f)
    print("저장", name)


def hbars(rows, name, xmax, w=7.9, h=4.2, fs=18, bh=0.64, xlabel="nMAE (%)", tight=False):
    # 가로 막대 그림. rows: (이름, nMAE, 색) 목록, 위 -> 아래 순서. xmax: x축 최대값
    # fs: 값 글자 크기, bh: 막대 두께, tight: constrained 대신 tight layout
    f, ax = new(w, h, layout=None if tight else "constrained")
    for i, (n, v, c) in enumerate(rows):
        ax.barh(-i, v, bh, color=c)
        # 막대 끝 값 표시
        ax.text(v + xmax * 0.015, -i, f"{v:.1f}", va="center", fontsize=fs, fontweight="bold")

    ax.set_yticks([-i for i in range(len(rows))], [n for n, *_ in rows], fontsize=16)
    ax.set(xlim=(0, xmax), xlabel=xlabel)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(f, name, tight)
