# BDD100K 실주행 차선 검수 실험

실제 주행 이미지에서 차선 품질을 추정하고 고정된 예산으로 오류 장면을 얼마나 찾아내는지 검증한다. 차선 인식기를 한 번 학습한 뒤 고정한다. 기존 온라인 설정과 배포 가중치는 변경하지 않는다.

## 자료와 분할

- [BDD100K 이미지](https://huggingface.co/datasets/Xing1210/bdd100k/tree/main)의 원본 ZIP을 [공식 MD5](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)와 대조한다.
- [TwinLiteNet+ 저자](https://github.com/chequanghuy/TwinLiteNetPlus/tree/90f1b8695ae311d5123b05f8534b2e11e42499d2#dataset)의 차선 및 주행가능영역 마스크를 사용한다. 두 마스크 모두 회색조 픽셀값이 1보다 크면 양성이다. 흰색·황색·정지선을 구별할 수 없으며 공식 BDD100K 차선 벤치마크 지표와 직접 비교할 수 없다.
- 환경 집계에만 [det_20의 이미지별 속성](https://www.kaggle.com/datasets/ronanjanet/bdd100k-labels)을 결합한다. 속성이 비었거나 undefined이면 unknown으로 남긴다.
- 자료를 이용할 때 [원본 이용 조건](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)을 확인한다. 데이터와 전체 결과는 저장소 밖에서 관리한다.

이 실험의 RGB ZIP은 미러의 SHA-256과 일치하지만 공식 ZIP의 MD5와 다르다. [첫 번째 배포본](https://www.kaggle.com/datasets/marquis03/bdd100k)과 [두 번째 배포본](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k)의 ZIP 디렉터리에서 100K JPEG 전체의 분할·이름·비압축 크기·CRC32가 일치하는지 대조한다. 원본 ZIP과 동일하다고 단정하지 않는다. 실제 비교 기록은 archives/rgb_sources.json에 저장한다.

공식 train에서 val과 중복된 ID·JPEG 해시를 제거하고 QA 32장, 차선 모델 학습 20,000장, 개발 2,000장, GP 적합 후보 5,000장을 분리한다. 순위 계산은 사진과 예측 결과만 읽는다. 공식 val의 정답 마스크와 환경 속성은 선별 목록의 해시를 저장한 다음 평가 단계에서 연다. 검증 분할의 같은 이미지로 모델을 조정하지 않는다. test는 쓰지 않는다.

## 재현 순서

저장소 루트에서 실행한다. DATA와 RUN은 쓰기 가능한 절대경로로 지정한다. 기존 결과를 이어받으려면 같은 RUN을 사용하고 새 실험이면 빈 경로를 사용한다. 호스트 Python에 NumPy, SciPy, OpenCV, Matplotlib이 필요하며 다운로드용 python3에는 requests가 필요하다. GPU 작업은 기존 RTX 50용 이미지를 사용한다. 마스크의 값은 저장소가 사용하는 TwinLiteNet+ 버전의 BDD100K.py를 따른다. 공식 비트 인코딩 차선 마스크를 이 로더에 넣지 않는다.

```bash
export DATA="<BDD100K data root>" RUN="<run directory>" PY="<python executable>"
export P=scripts/experiments/bdd100k_curve
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$DATA/archives" "$RUN/00_control"
python3 "$P/download.py"
tmux new-session -d -s bdd_watch "export DATA='$DATA' RUN='$RUN'; python3 $P/watch.py"
bash "$P/run.sh"
```

학습 전 별도 터미널에서 같은 환경을 지정하고 `01_dataset/qa_0.jpg`부터 네 장의 비교 시트를 확인한다. 차선 위치와 색상, 주행가능영역의 정렬 및 ROI 경계를 확인한 뒤 아래 명령으로 점검 결과를 기록한다. 문제가 있으면 원인을 먼저 해결한다.

```bash
"$PY" "$P/review_qa.py" --inspection "<inspection findings>"
```

실행기는 단계별 로그와 해시를 00_control에 남긴다. 완료된 단계는 재사용한다. 중단 후 1,000스텝 단위로 모델·AdamW·난수 상태를 복원한다. 1회차 학습 이후 인지모델을 추가 학습하지 않는다. 실도로 전용 모델의 검수 실험이 끝나면 별도로 고정된 MORAI 배포 모델의 직접 적용을 측정한다.

```bash
bash "$P/refit.sh"
bash "$P/compute.sh" check_live.py
bash "$P/report.sh"
env -u DATA "$PY" "$P/replay.py"
bash "$P/geometry.sh"
bash "$P/geometry.sh" --grid
"$PY" "$P/roi_examples.py"
"$PY" "$P/grid_summary.py"
"$PY" "$P/test_protocol.py"
```

## 평가 해석

BDD-B0는 무작위 초기화한 TwinLiteNet+ Medium이다. 차선 및 주행가능영역을 각각 이진 분할한다. 640×384 입력에서 상하 패딩 12픽셀을 제외한 640×360 전 영역을 사용한다. BDD-GP20은 기존 GP22의 정지선과 황색 차선 출력을 제외하고 주행가능영역과의 불일치 N·F를 유지한다. GP의 목적값은 프레임 전체의 차선 IoU다.

주 비교는 GP 적합용 1,400장 추출, 시드 42, 검수 예산 20%다. 무작위 기대값과 실제 반복 추출 평균을 구분한다. Entropy는 전체 픽셀의 평균 이진 엔트로피 내림차순이다. GP는 예측 IoU가 낮은 순으로 고른다. 보조 분석에는 5%·10% 예산, 적합 표본 50~1,400장 및 GP 시드 42·43·44를 사용한다. 같은 인지모델을 공유하므로 시드 차이는 GP 표본의 영향이다.

주요 오류는 고정 영상 영역에서 한 픽셀까지 일치를 허용한다. 근거리 GT 200픽셀 이상에서 재현율이 80% 미만이거나, 근거리 예측 50픽셀 이상 또는 상부·보닛 예측 합계 100픽셀 이상에서 해당 영역의 정밀도가 80% 미만이면 검수 대상 오류로 센다. 물리적 거리나 주행 안전성을 측정하는 지표로 해석하지 않는다. 별도로 엄격한 전체 IoU 0.25 미만 표본을 얼마나 회수했는지 집계한다. GT와 예측이 모두 비면 IoU를 미정의로 남기고 검수 후보에는 포함한다.

실험별 ID, 입력, 가중치, 실제 적합 수는 00_control, 01_dataset, 02_baseline, 04_gp를 참조한다. 검수 목록과 임계·정책 관련 점수는 05_selection, 정량 집계와 프레임별 원장은 06_analysis, 설명 그림은 07_figures에 저장한다.


## 단계별 실행과 독립성

- `run.sh`는 실험 기준과 자료를 검사하고 GPU로 학습과 특징 추출을 실행한다. 학습이 끝나면 `rank.py`에서 평가 자료의 RGB와 예측, train에서 얻은 GP 정답으로 순위 파일을 저장한다. `evaluate.py`에서 순위 해시를 검증한 다음에만 val 정답을 읽는다. 기존 MORAI 인지모델은 같은 절차에 `--transfer`를 사용한다. 실행 순서상 MORAI 비교는 BDD 평가 이후라 동일한 val을 다시 쓴다.
- `refit.sh`는 기존 MORAI 차선 모델의 22열을 그대로 쓴다. BDD train 표본 50·100·250·500·1,000·1,400장으로 IoU GP를 교체한 결과와, 기존 추정값에 기울기가 음수가 되지 않는 선형 보정만 적용한 결과를 분리한다. 차선 모델과 GP는 별도 실험 폴더에 보존한다. 운영 가중치는 수정하지 않는다.
- `report.sh`는 프레임 원장 검산, 라벨 지지 픽셀·검수 후보 구성 진단, 그래프와 사례 그림 생성을 맡는다. `replay.py`로 val 정답·환경 파일과 원장 접근을 막은 상태에서 저장된 특징으로 순위를 재현한다. `check_live.py`는 학습용 QA 32장을 운영 특징 추출기와 대조한다.
- `geometry.sh`는 별도 질문을 검증한다. 기존 평가에서 관찰한 보닛 위치 차이의 영향을 확인하기 위해 train 잔여분 5,000장을 새로 분리한다. 시뮬레이터 고정 20열, 보닛까지 근거리에 포함한 20열, 고정 ROI 없이 11열을 비교한다. 09_geometry에서 조건·모델·예측·점수를 확인한다. `geometry_rank.py`는 두 평가 집합의 순위를 함께 저장한다. `geometry_eval.py`에서 신규 5,000장의 정답을 연다. 기존 val은 보조 재확인이다.
- `geometry.sh --grid`는 첫 비교에서 사용한 5,000장도 제외하고 새 5,000장을 선택한다. 10_grid에 전체 화면 11열, 4행×2열 격자를 더한 55열, 격자 부분의 PCA 12축을 더한 23열을 평가한다. 09_geometry의 11열 GP 가중치는 그대로 재사용한다. `geometry_check.py`가 PCA 학습 ID, 표준화 통계, 설명 분산과 선별 장수를 검증한다.
- `watch.py`는 진행 기록만 담당한다. 결과표와 그림 검산이 끝나면 00_control에 verified.done 확인 파일을 작성하거나 `touch "$RUN/00_control/stop_watch"`로 기록을 종료할 수 있다. 학습과 선별은 독립적으로 실행된다.

## 2026-12-21 측정값

BDD 전용 차선 모델의 val 10,000장에서 고정 영역 기준 주요 오류가 8,113장이었다. 2,000장을 검수했을 때 무작위 기대는 1,622.6장, 픽셀 엔트로피는 1,884장, IoU GP는 1,030장, 공간 GP는 1,918장이었다. IoU GP는 낮은 IoU 순서로 고른 주 비교이고, 같은 표본에서 공간 오류를 직접 학습한 GP는 보조 비교다. 전체 IoU가 낮아도 근거리 기준에 해당하지 않는 장면이 있다. 두 GP의 시드 42 추출은 1,400장 중 IoU가 정의된 1,337장을 사용했다.

모의 주행 모델을 고정한 비교에서는 평균 차선 IoU가 2.07%였다. 같은 검수 예산에서 무작위 기대 1,713.6장, 엔트로피 1,989장, 기존 Gate 1,981장이었다. 현재 모델의 실도로 배포나 재학습 효과를 입증하는 실험으로 해석하지 않는다.

### 카메라 구도 검증

`roi9-front-v1`은 수평 화각 90도, 높이 1.2 m, 피치 2도인 카메라의 보닛 위치를 사용한다. 실도로 검증 10,000장 중 3,901장에서는 해당 위치에도 정답 차선이 있다. 새 5,000장에서 평균 IoU 추정 MAE는 기존 20열 0.0842, 하단까지 사용한 20열 0.0817, 전체 화면 11열 0.0720이었다. 검수 예산 1,000장에서 고정 영역 주요 오류를 찾은 수는 공간 GP 기준 각각 957, 963, 934장이었다. 품질과 검수 목표를 나눠 비교한다.

전체 화면은 밝기·질감·대비, 차선 픽셀 수와 확률, 도색 단서와 차선 예측의 관계, 주행가능영역 불일치 등 11열이다. 4행×2열은 각 320×90 픽셀에서 밝기, 로그 차선 면적, 확률과 이진 예측의 겹침 추정치, 주변 대비, 차선과 주행가능영역 불일치를 측정한다. 2행과 3행, 3행과 4행에서 각각 정규화 면적 차이와 겹침 추정치 차이를 계산해 총 44열을 더한다. PCA는 이 중 44열만 학습 표본으로 표준화한 뒤 12개 성분으로 줄인다. 물리적 근거리·원거리는 가정하지 않는다.


두 번째 신규 사진 5,000장에서 11열, 55열, 23열의 평균 IoU 추정 MAE는 0.07314, 0.07728, 0.07567이었다. IoU 0.25 미만 2,095장 중 11열로 평균 814.7장을 찾았다. 전체 5,000장 중 검수량 1,000장을 무작위 추출하는 경우 기대값은 419장이다. 공간 GP의 고정 영역 주요 오류 발견 수는 각각 927, 939, 932장이었다. 격자와 11열 간 공간 검수 정밀도 차이의 95% 구간이 0을 포함했다. 카메라별 구역을 다시 정의하기 전까지 실도로 전체 품질의 비교 기준으로 11열을 권한다. 기존 MORAI 배포와 독립된 결과다.

## 역할별 격자와 체크포인트 재검증

기존 두 가지 카메라 비교가 끝난 같은 RUN에서 실행한다. 호스트 Python에는 scikit-learn도 필요하다. 네트워크에 접근하지 않는 특징 추출 컨테이너에 코드·동일 RGB·체크포인트·해시 기록만 읽기 전용으로 전달한다. 저자 마스크와 속성은 본 평가 사진의 순위 파일을 고정한 뒤 결합한다.

```bash
"$PY" "$P/test_role.py"
bash "$P/role.sh"
bash "$P/role.sh" --stage
```

- `11_role`은 기존 실험과 ID·JPEG 해시가 겹치지 않는 10,000장과 기존 val을 나눠 채점한다. 11열 GP, 격자, 부분 PCA, 상부 환경 및 하부 도로에 맞춘 35열, 관계 44열, 그룹별·개별 ARD를 비교한다. 단순 신뢰도·단조 회귀·단일 특징 GP도 포함한다.
- `12_stage`는 앞의 10,000장도 제외한 별도 10,000장에 BDD-B0의 5,000·10,000·15,000스텝 체크포인트를 적용한다. 각 모델로 GP 데이터의 정답 IoU를 새로 계산해 11열 GP를 적합하고, 5,000스텝에서 적합한 GP를 그대로 썼을 때와 비교한다.
- 두 실험의 주 검수 대상은 전체 IoU가 0.25 미만인 프레임이다. 신뢰도 상위 25%에서 20%를 고른 진단은 기본 예산과 합산하지 않는다. `design.json`, `comparison.csv`, `intervals.csv`, `audit.json`에서 실험별 설계·수치·짝지은 비교·검산 범위를 확인한다.
- 보존본에서 `bash "$P/role.sh" --verify`와 `bash "$P/role.sh" --stage --verify`는 저장된 특징과 가중치로 점수와 순위를 재현하고, 마스크를 다시 풀어 TP·FP·FN과 분모를 확인한다. GPU 추론이나 적합은 반복하지 않는다.

## 공개 TwinLiteNet+ Medium 재평가

기존 BDD-B0 가중치와 준비가 끝난 같은 RUN을 사용한다. [저자 배포 폴더](https://drive.google.com/drive/folders/1EqBzUw0b17aEumZmWYrGZmbx_XJqU-vz?usp=sharing)의 medium.pth를 `$RUN/13_medium/medium.pth`에 둔다. 공개 파일의 SHA-256은 `04a7959946f687482256d1a499ee4e0ab5d523e9c1760be41e7e797dc65066ff`다. 이 실험은 두 인지모델을 고정한다. GPU 컨테이너는 차선 추론과 특징 추출에만 사용한다. 기존 실험 출력과 구분해 13_medium 아래에 기록한다.

```bash
"$PY" "$P/medium_plan.py"
bash "$P/medium_gpu.sh"
"$PY" "$P/medium_rank.py"
"$PY" "$P/medium_eval.py"
"$PY" "$P/medium_verify.py"
"$PY" "$P/medium_summary.py"
```

- 차선 인식은 [저자 로더](https://github.com/chequanghuy/TwinLiteNetPlus/blob/90f1b8695ae311d5123b05f8534b2e11e42499d2/BDD100K.py)의 선형 GT 축소와 회색값 1 초과 규칙을 적용한다. [저자 평가](https://github.com/chequanghuy/TwinLiteNetPlus/blob/90f1b8695ae311d5123b05f8534b2e11e42499d2/utils.py)에 맞춰 고정된 val.csv 순서에서 16장씩 합산한 차선 IoU의 평균을 사용한다. 기존 최근접 GT 처리와 사진별 평균, 픽셀 합산 값도 detection.csv에 분리한다.
- 두 11열 GP는 각 인지모델의 **사진별** IoU로 따로 적합한다. full은 train에서 분리한 GP 자료로 적합하고 val 전체를 검증한다. train8k와 cal8k는 각각 train 또는 미리 떼어 둔 val 2,000장에서 적합한 GP를 같은 나머지 8,000장에 적용한다. 전체 순위는 val 보정 자료를 읽기 전에 고정한다. GP 적합과 각 평가 사이의 ID와 JPEG 해시 중복을 검사한다.
- 검수 예산 20%, 저품질 기준 IoU 0.25 미만을 유지한다. 두 마스크가 모두 빈 경우 GP 적합 및 MAE에서 제외하고 검수 예산에는 포함한다. comparison.csv의 scope=all이 기본 결과다. intervals.csv는 같은 사진을 짝지어 재표집한 차이의 구간이다. audit.json은 픽셀 재집계와 시드별 검산을 기록한다. 보존본에서 검산만 하려면 medium_verify.py를 실행한다.

## 실도로 검수와 재현 실험

13_medium의 확인 파일, 같은 데이터 디렉터리와 두 인지모델이 필요하다. 이전 절의 `RUN`, `DATA`, 호스트 Python `PY`를 지정하고 저장소 루트에서 실행한다. 이 절에서는 인지모델 가중치를 고정한다. 호스트에서 NumPy, SciPy, scikit-learn, OpenCV, Matplotlib과 한글 글꼴을 사용한다. 누락된 추론을 채울 때는 같은 RTX 50 Docker 프로필을 사용한다. 실행 중에는 같은 RUN에 다른 실행기를 동시에 띄우지 않는다.

```bash
export P=scripts/experiments/bdd100k_curve
bash "$P/real_review.sh" --run
bash "$P/real_review.sh" --verify
bash "$P/real_review.sh" --replay
bash "$P/real_review.sh" --blind
bash "$P/real_review.sh" --quality
bash "$P/real_review.sh" --raw
bash "$P/real_review.sh" --controls
bash "$P/real_review.sh" --audit
```

- `--run`은 14~29단계를 순서대로 계산한다. 완료 표식이 있으면 기록을 확인하고 재사용한다. 그림 파일은 다시 내보낸다. `--figures`는 그림만 갱신한다.
- `--verify`는 단위 테스트, 마스크·순위·그룹별 분리, 1장/16장 재집계, 사진별 원장을 확인한다. 재현 계산은 별도 옵션이다.
- `--replay`는 23_replay에 별도로 추론하고 중간 입력에서 다시 적합한 결과를 원본과 대조한다. `--blind`는 입력 7열과 적합용 정답만 전달한 별도 scikit-learn 구현으로 GP를 검산한다. 평가 사진의 GT와 기존 점수는 작업 프로세스에 전달하지 않는다. 재실행 시 두 옵션 모두 완료된 계산을 재사용한다.
- `--quality`는 동일 8,000장에서 검산한 7열·11열 GP와 단조 보정 신뢰도의 IoU 오차와 그림을 내보낸다. `24_report/numeric.csv`는 숫자 예측 오차, `label_support.csv`는 GP 후보와 검증 자료에서 정답과 예측이 차지한 면적이다. `mask_support.csv`는 행별 연속 양성 구간 길이를 비교한다. 카메라 구도와 선의 방향에 영향을 받으므로 실제 차선 도색 폭 측정과 구분한다.
- `--raw`는 원본 압축 파일의 지문, train·val 사진의 실제 바이트, 로컬 JPEG 묶음과 BDD-B0 학습 당시 마스크를 검산한다. 이 단계에서는 기존 학습용 최근접 축소를 재현한다. 검증용 선형 보간은 `compact_recount.py`가 별도로 다룬다.
- `--controls`는 기존 28단계와 보고서를 불러오지 않는 임시 폴더에서 동일한 입력으로 7열 GP, 로지스틱, 신뢰도, 보완 규칙, 비교표를 재생성한다. 완료 뒤 `24_report/control_replay.csv`에 검산 기록을 남긴다.
- `--audit`는 위 단계가 모두 끝나야 실행된다. 13~30단계의 완료 표식과 기록된 참조 파일을 검사하고 `24_report/artifacts.sha256`을 RUN 기준으로 다시 읽어 대조한다. 전체 원본 데이터의 백업 점검과는 범위가 다르다.

| 단계 | 질문과 산출물 |
|---|---|
| 14_review | IoU 회귀와 저품질 검수 순위를 분리한다. 검증 세트에서 2,000장을 보정용으로 떼어 두고 나머지 8,000장을 평가한다. BDD-B0에는 이전에 열지 않은 12,960장도 사용한다. 설계·순위·GT·결과를 따로 남긴다. |
| 15_reliability, 16_omissions, 17_context | 5분할을 20회 구성해 보정 표본 수, GP 불확실성, 빈 예측에서의 완전 미검출, 인코더 특징 추가를 비교한다. ID 앞부분과 동일 JPEG 해시를 묶는다. 실제 카메라나 세션은 식별되지 않는다. |
| 18_shift, 19_transfer, 20_alarms | 보정 사진의 구성, 새 환경에 적은 라벨로 적용하는 방법, 사진별 임계값과 고정 검수 예산의 차이를 검토한다. |
| 21_acquisition, 25_weather | 보정 라벨 50장을 추가할 때 불확실성과 밝기, 추정 IoU가 야간·비·눈 사진을 얼마나 확보하는지 확인한다. |
| 22_spatial | 고정 영상 영역의 오류 표적과 사진 전체의 IoU 표적을 따로 채점한다. 실거리나 주행 위험을 뜻하지 않는다. |
| 26_source, 27_features, 28_compact | 공개 Medium과 BDD-B0에 같은 검증 사진 10,000장을 사용한다. 적합 분할과 비교 목적을 구분해 7·15·18열 및 GP·로지스틱·신뢰도 순위를 대조한다. |
| 23_replay, 29_single, 30_blind | 원본 RGB 재추론, 배치 크기 비교, 별도 GP 구현으로 재현성을 확인한다. |
| 24_report | `matched_8k.csv`는 동일 사진의 적합 출처 대조, `input_groups.csv`는 입력 비교, `environment.csv`는 사후 태그별 집계다. `public_full_review.csv`와 `b0_full_review.csv`는 사진별 순위와 검산 원장이다. |

### 결과를 읽는 규칙

`*_full`은 train의 5,000장 중 매번 1,400장으로 적합하고 val 10,000장을 평가한다. `*_val`은 val 안에서 보정용 2,000장 중 1,400장을 골라 나머지 8,000장을 평가한다. `b0_fresh`는 BDD-B0 전용 12,960장이다. 각 구성에서 시드 42·43·44는 적합 표본을 바꾼다. 검수량은 매번 평가 사진의 20%다.

한쪽 마스크만 비면 IoU는 0이다. 둘 다 비면 IoU는 정의되지 않아 수치 회귀와 MAE에서 제외하되 검수 후보에 남기고 적중은 0으로 센다. `iou_gp7`은 IoU 회귀, `gp7_low`는 IoU 0.25 미만 여부를 0/1로 회귀한 검수 순위다. `gp7_low_mass90`은 완전 미검출 위험이 있는 빈 예측을 먼저 검수한다. 보정 자료에서 완전 미검출인 사례들의 차선 확률 총합 하위 약 10% 지점을 사용한다. 90% 회수 보장은 없다. 원장의 순위는 1부터 시작하며 전체 검증에서 순위가 2,000 이하인 사진을 검수한다. 실측 IoU가 빈 칸이면 두 마스크 모두 빈 경우다.

14단계의 첫 비교 이후 관측한 같은 사진으로 7열과 보호 규칙을 추가 분석했다. 조건을 고른 뒤의 독립 시험과 구분한다. 반복 분할과 구현 대조는 새 사진 수에 더하지 않는다. MORAI 배포 설정은 이 절의 연구와 별도로 유지한다.

`compact_groups.py`는 기존 검수 순서를 고정하고, 접근 가능한 인지모델 학습·개발·QA·GP 적합 후보에 같은 ID 앞부분이 있는 사진과 완전 중복 JPEG를 제외해 다시 집계한다. 한 그룹에 한 장만 남기는 경우도 함께 저장한다. `24_report/split_overlap.csv`, `group_members.csv`, `group_sensitivity.csv`에서 대조한다. 첫 결과를 확인한 뒤 시행한 민감도 분석이며 공개 인지모델의 실제 학습 ID 목록은 확보하지 못했다.

## 발표용 실도로 사진

[실험 결과와 해석](../../../docs/experiments/bdd100k-20261221/README.md)에서 전체 val의 검수 결과와 보정 실험을 구분한다. 보고서 생성용 한글 글꼴은 시스템에 설치하거나 `BDD_FONT_DIR`로 Malgun Gothic 파일이 있는 디렉터리를 지정한다.

13단계의 예측 마스크와 24단계의 사진별 원장을 만든 다음 같은 `DATA`, `RUN`에서 다음 명령으로 실제 사진을 추출한다. 재실행할 때는 `--out`으로 존재하지 않는 새 폴더를 지정한다.

```bash
"$PY" "$P/visible_lanes.py"
(cd "$RUN/31_visible_lanes" && sha256sum --check SHA256SUMS)
```

- 차선이 길게 보이는 장면을 평가 후 직접 골랐다. 공개 Medium의 검증 사진을 사용하며 순위나 적합 결과를 변경하지 않는다.
- `preview.jpg`는 원본 12장의 목차다. `rgb`는 원본 JPEG 바이트, `masks`는 640×360 평가 격자의 예측·정답 이진 PNG, `pairs`는 원본·예측·정답 순서의 비교 그림 6개다. `cases.csv`에 ID, 해시, TP·FP·FN, IoU, 시드별 GP 순위를 남긴다.
- 추출 전에 JPEG와 입력 원장의 해시를 확인하고 마스크에서 다시 계산한 수치를 원장과 대조한다. 비교 그림의 선별 여부는 전체 val 순위에서 시드 42의 상위 2,000장으로 정한다. [발표용 사진과 비교 그림](../../../docs/experiments/bdd100k-20261221/figures/README.md)은 팀 저장소에서 볼 수 있다. 전체 데이터와 마스크, 묶음 ZIP은 로컬에 보관한다.
