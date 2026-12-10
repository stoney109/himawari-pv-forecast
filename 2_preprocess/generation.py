# 발전량 원본 정리. 한국남부발전 시간별 발전량 CSV 5개
# 공공데이터포털 파일데이터 한국남부발전(주)_{발전소} 태양광발전실적
# - IS 인천수산정수장 (https://www.data.go.kr/data/15043402/fileData.do)
# - YR 영월철도부지 (https://www.data.go.kr/data/15043400/fileData.do)
# - SC 삼척소내 (https://www.data.go.kr/data/15043391/fileData.do)
# - BY 부산역선상주차장 (https://www.data.go.kr/data/15095380/fileData.do)
# - HC 화촌주민참여형 (https://www.data.go.kr/data/15096136/fileData.do)
# 원본 형식: cp949, 행: 날짜 × 호기, k열 = (k−1)~k시 발전량, 단위 kWh
# 출력:
# - data/check/generation_hourly.csv: 발전소 × 시각 1행, 시간별 발전량
# - data/check/stop_days.csv: 종일 발전 0인 정지일

import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import GEN, CHECK, PERIOD, PLANTS, split_of

CHECK.mkdir(parents=True, exist_ok=True)
long, stops = [], []
for code, r in PLANTS.iterrows():
    f, = [f for f in GEN.glob("*.csv") if r.file_kw in f.name]                 # 발전소 이름이 파일명에 든 CSV 선택
    df = pd.read_csv(f, encoding="cp949")
    df["date"] = pd.to_datetime(df.iloc[:, 0].astype(str).str[:10])            # 첫 열: 날짜
    # 둘째 열: 발전 설비 번호 (n호기). 모두 1호기만 사용 ('삼척소내': 1~4호기가 존재하는 케이스)
    df = df[(df.iloc[:, 1] == 1) & (df.date >= PERIOD[0]) & (df.date <= PERIOD[1])]
    H = df[[str(i) for i in range(1, 25)]].apply(pd.to_numeric, errors="coerce")   # 시간 열 1~24만. 총량·평균·최대·최소 요약 열 제외
    w = pd.concat([df[["date"]].reset_index(drop=True),
                   H.reset_index(drop=True)], axis=1).sort_values("date").reset_index(drop=True)
    stop = w.date[w.iloc[:, 1:].fillna(0).sum(axis=1) <= 0]                   # 일 합계 0 -> 정지일, 결측은 0으로 계산
    stops += [dict(code=code, date=d.date(), 구간=split_of([d])[0]) for d in stop]
    m = w.melt(id_vars="date", var_name="col", value_name="kwh")              # 날짜 × 24열 -> 시각별 행
    m["end_kst"] = m.date + pd.to_timedelta(m.col.astype(int), unit="h")      # k열의 끝 시각 k시
    m["code"] = code
    long.append(m[["code", "end_kst", "kwh"]])

pd.concat(long).sort_values(["code", "end_kst"]).to_csv(CHECK / "generation_hourly.csv",
                                                        index=False, encoding="utf-8-sig")
pd.DataFrame(stops).to_csv(CHECK / "stop_days.csv", index=False, encoding="utf-8-sig")
print("정지일", pd.DataFrame(stops).groupby("code").size().to_dict())     # 발전소별 정지일 수
