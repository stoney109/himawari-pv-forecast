# himawari-pv-forecast

**2026년 2학기 데이터사이언스최신동향 기말프로젝트** — 위성 영상을 활용한 태양광 발전량 예측

| 이름 | 학번 | 소속 |
|---|---|---|
| 공다원 | 2023111774 | 데이터사이언스학과 |
| 장예서 | 2023111809 | 데이터사이언스학과 |

<br>

**🔷 개요 |**
히마와리 위성 영상과 기상청 예보로 국내 태양광 발전소 5곳의 3시간·6시간·다음 날 발전량 예측.

**🔷 평가 구간 |** 2025-03-01~2026-02-28.

| 과제 | baseline nMAE | 최종 모델 nMAE |
|---|---|---|
| 3시간 | smart persistence 21.0% | CNN-LSTM·GBM 앙상블 13.6% |
| 6시간 | smart persistence 25.2% | 3시간·다음 날 모델 분기 결합 14.1% |
| 다음 날 | persistence 36.2% | CNN-LSTM·GBM 앙상블 14.9% |

<br>

## 파이프라인

![파이프라인](figures/pipeline.png)

데이터 수집 `1_collect` → 전처리 `2_preprocess` → 모델링 `3_model` → 결과 `4_analysis`, `5_figures`. 그림의 03~06은 발표자료 장 번호.

<br>

## 폴더

```
1_collect/       수집. satellite · asos · short_forecast · ldaps
2_preprocess/    전처리. generation → h8_h9_ratio → match → hourly · daily → combine
3_model/         학습·평가 노트북, Colab
  train_3h            3시간 모델
  train_nextday       다음 날 모델
  train_6h_direct     위성 6시간 직접 예측, 6시간 비교 대상
  combine_6h          예측 시간별 비교, 6시간 분기 결합
4_analysis/      저장된 예측으로 분석, 학습 없음
5_figures/       그림 생성 → figures/
common.py        여러 스크립트가 함께 쓰는 설정·함수. 데이터 경로, 구간 날짜, 발전소 정보, nMAE, bootstrap
data_sample/     데이터 샘플
```

- 실행 화면: `3_model` 폴더 내의 노트북(.ipynb) 출력이 실제 실행 결과
- 그림: `figures/figNN_*.png`의 NN = 발표자료 그림 번호, `extra_*`는 부록

<br>

## 데이터 출처

| 자료 | 출처 | 수집 |
|---|---|---|
| 발전량 | 공공데이터포털 파일데이터<br>`한국남부발전(주)_{발전소} 태양광발전실적` | 수동 다운로드 후 `data/generation/`에 배치 |
| 위성 영상 | NOAA Open Data Dissemination, AWS S3 `noaa-himawari8`, `noaa-himawari9`. AHI L1b 전구 영상 B03 | `satellite.py`, 인증키 불필요 |
| 기상 관측 | 공공데이터포털 [기상청 지상(종관, ASOS) 시간자료 조회서비스](https://www.data.go.kr/data/15057210/openapi.do) | `asos.py`, 공공데이터포털 인증키 `kma_key.txt` |
| 단기예보 | [기상청 API허브](https://apihub.kma.go.kr) 단기예보 격자자료 `nph-dfs_shrt_grd` | `short_forecast.py`, API허브 인증키 `kma_hub_key.txt` |
| LDAPS 일사 예보 | 기상청 API허브 수치모델 지점 자료 `um_grib_pt_tmfc.php` | `ldaps.py`, `kma_hub_key.txt` |

| 발전소 | 공공데이터포털 |
|---|---|
| 인천수산정수장 | [15043402](https://www.data.go.kr/data/15043402/fileData.do) |
| 영월철도부지 | [15043400](https://www.data.go.kr/data/15043400/fileData.do) |
| 삼척소내 | [15043391](https://www.data.go.kr/data/15043391/fileData.do) |
| 부산역선상주차장 | [15095380](https://www.data.go.kr/data/15095380/fileData.do) |
| 화촌주민참여형 | [15096136](https://www.data.go.kr/data/15096136/fileData.do) |

- 삼척소내 발전소 데이터 원본에는 1~4호기 행이 있으며, 그 중 설비 용량과 맞는 1호기 행만 활용
- 인증키 파일은 별도의 경로에 존재
- 데이터 파일 미포함. `data/`에 생성, `data_sample/`는 하루 치 데이터 샘플

## 데이터 구조

스크립트를 실행하면 레포 최상위의 `data/` 아래에 차례로 생성. 우측은 관련 코드.

```
data/
  generation/      발전량 원본 CSV 5개                  ← 수동 다운로드
  korea/           한반도 위성 영상, 월별 npz            ← satellite.py
  weather/         ASOS 관측, 단기예보, LDAPS            ← asos.py, short_forecast.py, ldaps.py
  check/           중간 표: 시간별 발전량, 정지일, 통합 표  ← generation.py, match.py
  crops/           발전소별 크롭 영상                    ← match.py
  track_3h/        3시간 표본                           ← hourly.py
  track_daily/     다음 날 표본과 영상                   ← daily.py
  track_combine/   6시간 결합용 시간별 정답               ← combine.py
  result/          학습 결과                            ← 3_model 노트북
```

주요 파일

| 파일 | 형태 | 한 행 또는 한 장 |
|---|---|---|
| `data/check/hourly_all.csv` | 130,050행 × 31열 | 발전소 × 날짜 × 05~19시. 발전량, 영상 밝기 요약, 관측 |
| `data/crops/crop_{코드}.npy` | (26010, 81, 97) float16 | 발전소 중심 크롭. 첫 축 = 1,734일 × 15시각 |
| `data/track_3h/samples.csv` | 94,732행 × 36열 | 발전소 × 날짜 × 예측 시각. 정답 `y3`, 영상은 `idx`로 크롭 행 참조 |
| `data/track_daily/samples.csv` | 8,670행 × 241열 | 발전소 × 날짜. 정답 `y_next`, 관측·단기예보·LDAPS |
| `data/track_daily/img_*.npy` | (1734, 15, H, W) float16 | 날짜 × 시각. 발전소 주변 41×49, 한반도 축소 35×48 |

`data_sample/`: 위 단계를 삼척 2024-05-02 하루로 자른 파일. 12시 예측 표본은 `idx` 15997, 정답 `y3` 2.386.

## 전처리

### 정제

| 내용 | 이유 | 코드 |
|---|---|---|
| 정시 영상이 없으면 앞뒤 20분 안의 가장 가까운 영상으로 대체. 109건, 대부분 10분 전 영상을 활용 | 일부 시각의 원본 파일 누락 | `1_collect/satellite.py` |
| 하루 종일 0인 발전 정지일 NaN. 58건 | 설비 정지는 날씨와 무관. 정답으로 쓰면 노이즈로 학습될 가능성이 존재 | `2_preprocess/generation.py` |
| 당일 날씨가 맑은데 10~14시 발전 0이 2시간 이상인 날을 의심일로 표시, 다음 날 모델 학습에서 제외. 34건 | 출력제어·고장으로 추정 | `2_preprocess/daily.py`, `train_nextday` |
| 기상 관측의 결측값<br>① 3시간 이내 공백: 선형 보간<br>② 일조 결측값: 0<br>③ 나머지: 학습 구간의 같은 지점·월·시각 평균 | 결측률 0.3% 미만, 존재하는 데이터의 정보 손실 최소화<br>일조 결측의 대부분은 기상청이 원래부터 빈 값으로 return하는 밤 시간 | `common.py` `load_hourly` |

### 정합

| 내용 | 이유 | 코드 |
|---|---|---|
| 모든 자료를 KST 기준으로 통일.<br>h시 자료 = h시 영상 + h~h+1시 발전량 + h시까지의 관측 | 출처마다 시각 표기가 다름. 위성은 UTC, 발전량 원본은 끝 시각 표기로 1열 = 0~1시, 기상청 일조는 h시 값 = h−1~h시 누적 | `2_preprocess/match.py` |
| 8호 영상 밝기 × 0.944. 9,064장 | 두 위성의 센서 차이로 같은 하늘을 8호가 더 밝게 기록. 동시 운영 기간의 같은 시각 영상으로 밝기 보정값 산출 | `2_preprocess/h8_h9_ratio.py` |
| 발전소 주변 영상만 사용<br>3시간: 사방 약 1°<br>다음 날: 사방 약 0.5° + 한반도 축소 영상 | 3시간 뒤까지는 근처 구름이 발전량을 좌우<br>다음 날은 멀리서 들어오는 구름도 영향 | `match.py`, `daily.py` |
| 발전소별 기상청 지점: 후보 중 일조와 발전량의 상관 최대 지점 | 거리 대신 실제 자료로 대표 지점 선택. 학습 구간만 사용 | `match.py` |
| 발전량 ÷ 설비 용량 | 5곳의 규모 차이 제거, 한 모델로 학습하기 위함 | `match.py` |

### 누수 방지

| 내용 | 이유 | 코드 |
|---|---|---|
| 입력은 예측 시점 전에 알 수 있는 값만. 3시간은 h시까지, 다음 날은 D일 20시 전 | 미래 정보가 들어가면 실제로는 쓸 수 없는 모델로, 추정의 문제로 변질됨 | `hourly.py`, `daily.py` |
| 원본 CSV의 총량·평균 열 미사용 | 같은 날 총량에는 예측 시점 이후 발전량이 포함. 필요한 합계는 시간별 값에서 직접 계산 | `generation.py` |
| 정규화 통계, smart persistence 평소 값, 6시간 시간 비율은 학습 구간만으로 계산 | 검증·평가 구간 정보 유입 방지 | 각 노트북 `zs`, `hourly.py`, `combine_6h` |
| 학습·검증·평가를 날짜로 분할 | 무작위 분할 시 날씨가 비슷한 이웃한 날이 학습과 평가에 함께 들어감 | `common.py` `SPLITS` |

## 그 외 실험

현 레포와 별도로 비교 등을 위해 진행한 검증 구간 실험 내용

| 실험 | 결과 | 결론 |
|---|---|---|
| 다음 날 모델 버전별 최고 | 영상·관측 25.5 → +단기예보 16.2 → +LDAPS 14.0 | 예보 둘이 주된 정보 |
| 오늘 총량 추정 | 발전 기록만 30.8 → 영상·관측 포함 8.5 | 영상이 구름을 읽는지 확인용. 지나간 날은 계량값이 있어 결과에서 제외 |
| 모델 종류, 입력 고정 | 3시간 Ridge 18.34, RF 13.94, MLP 13.95, GBM 13.61. 다음 날 15.56, 14.86, 16.05, 14.31 | 비선형 모델 간 차이보다 입력 정보 차이가 큼 |
| 학습 기간 길이, 다음 날 GBM | 12·18·24·33개월 → 15.0·14.6·14.7·14.4 | 기간 연장 효과 작음 |
| LDAPS 시간 비율로 총량 배분 | 06시 +142%, 18시 +43% 과대 | 학습 구간 평균 시간 비율 채택 |
| 단기예보·LDAPS 예측 차이 3등분 | 앙상블 nMAE 10.6·13.4·18.9 | 두 예보가 엇갈린 날 오차 큼 |

## 재현

```
python 1_collect/satellite.py
python 1_collect/asos.py
python 1_collect/short_forecast.py
python 1_collect/ldaps.py
python 2_preprocess/generation.py
python 2_preprocess/h8_h9_ratio.py
python 2_preprocess/match.py
python 2_preprocess/hourly.py
python 2_preprocess/daily.py
python 2_preprocess/combine.py
```

1. 레포 최상위에서 위 순서로 실행. Python 3.11, `requirements.txt`
2. 학습 입력을 Google Drive에 업로드. `data/` 아래 구조 그대로
   ```
   MyDrive/himawari/
     track_3h/        samples.csv, norm_stats.json
     track_daily/     samples.csv, norm_stats.json, img_local_{코드}.npy 5개, img_wide.npy, img_mask.npy
     track_combine/   hourly_cf.csv
     crops/           crop_{코드}.npy 5개, frame_index.csv
   ```
3. Colab에서 `train_3h` → `train_nextday` → `train_6h_direct` → `combine_6h`. 결과는 `MyDrive/himawari/result/`에 저장
4. 드라이브 `result/` 폴더를 `data/result/`로 그대로 내려받은 뒤 `4_analysis`, `5_figures` 실행

- 노트북은 Colab 기준. NVIDIA GPU가 있는 PC에서는 노트북 앞쪽 셀의 드라이브 연결·글꼴 설치 줄을 지우고 `DRIVE_DIR`, `ROOT`를 `data/` 경로로 바꾸면 업로드 없이 실행

- 전처리·분석: 다시 실행해 기존 산출물과 값 일치 확인
- 신경망: GPU 연산 비결정성으로 재실행 시 소수점 차이 가능. GBM은 seed 고정으로 동일
- LDAPS: 2026-03-31 이후 생산 중단. 과거 자료의 계속 제공 여부는 미확인
