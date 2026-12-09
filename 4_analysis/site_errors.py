# 발전소별 평가 구간 nMAE 집계. 3시간·6시간·다음 날 최종 모델, 저장된 예측만 사용
# 주의: 발표 시각이 3시간은 06~16시, 6시간은 06~13시로 달라 열끼리 크기 비교 불가
# 입력:
# - data/result/track_3h/v3/by_site_3h_test_trva.csv: 3_model/train_3h의 발전소별 nMAE
# - data/result/track_combine/v1/six_h_preds.csv: 3_model/combine_6h의 시간별 예측
# - data/result/track_daily/v5/preds_y_next_trva.csv: 3_model/train_nextday의 최종 모델 예측
# 출력:
# - data/check/site_errors.csv: 발전소별 nMAE %

import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 상위 폴더 common.py 불러오기용
from common import DATA, CHECK, PLANTS, nmae

R = DATA / "result"

# 3시간: 발전소별 nMAE를 그대로 사용, 최종 앙상블 열
s3 = pd.read_csv(R / "track_3h/v3/by_site_3h_test_trva.csv",
                 index_col=0)["앙상블 NN+GBM"]

# 6시간·다음 날: 평가 구간 예측만
s6 = (pd.read_csv(R / "track_combine/v1/six_h_preds.csv",
                  usecols=["code", "구간", "y", "분기", "스마트 지속"])
        .query("구간 == '평가'"))
nd = (pd.read_csv(R / "track_daily/v5/preds_y_next_trva.csv")
        .query("구간 == '평가'"))

# 발전소별 nMAE %. 6시간은 분기 결합과 smart persistence
T = pd.DataFrame({
    "발전소": PLANTS.name,
    "3시간": s3,
    "6시간": s6.groupby("code").apply(
        lambda d: nmae(d.y, d.분기), include_groups=False),
    "6시간 smart persistence": s6.groupby("code").apply(
        lambda d: nmae(d.y, d["스마트 지속"]), include_groups=False),
    "다음 날": nd.groupby("code").apply(
        lambda d: nmae(d.y, d["앙상블 NN+GBM"]), include_groups=False),
}).round(1)
T.to_csv(CHECK / "site_errors.csv", encoding="utf-8-sig", index_label="code")
print(T.to_string())
