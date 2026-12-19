# 6시간 분기 예측용 시간별 정답 생성
# 행: 발전소 × 날짜 × 시각 h
# 정답 cf: h~h+1시 발전량 ÷ 설비 용량
# 출력:
# - data/track_combine/hourly_cf.csv: 3_model/combine_6h 입력

import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import DATA, CHECK

OUT = DATA / "track_combine"
OUT.mkdir(exist_ok=True)

# 시간별 통합 표 중 발전소·날짜·시각·발전 비율·정지일 열만 로드
H = pd.read_csv(CHECK / "hourly_all.csv", usecols=["code", "date", "hour", "cf", "stop_day"])
H["cf"] = H.cf.mask(H.stop_day)                  # 정지일 발전량 비움 -> 정답에서 제외
H[["code", "date", "hour", "cf"]].to_csv(OUT / "hourly_cf.csv", index=False, encoding="utf-8-sig")
