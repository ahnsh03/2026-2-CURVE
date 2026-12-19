# 재현과 파일 확인

[주요 결과](README.md) · [계산과 자료 분리](METHODS.md) · [실행 스크립트](../../../scripts/experiments/quality_inputs_20261219/reproduce.sh)

## 자료와 환경

CURVE 저장소 루트에서 실행한다. GP 적합·평가는 Python, NumPy, SciPy, OpenCV로 실행하며 시각화와 테스트에는 Matplotlib, pytest를 사용한다. GPU 추출은 기존 로컬 Docker 이미지 `ml-perception:rtx50-cu128`을 사용한다. 실제 실행 버전은 Python 3.12.13, NumPy 2.5.5, SciPy 1.18.1, OpenCV 5.1.0, Matplotlib 3.11.2, pytest 8.4.2다. 컨테이너에서는 PyTorch 2.7.1과 NumPy 2.2.6을 사용했다. 실행 이미지와 원본 볼륨은 내려받지 않는다. [체크포인트 색인](../study-index/weights.csv)의 runs 저장소와 이전 검증의 다음 기록이 필요하다.

|볼륨|원본 하위 폴더 또는 파일|
|---|---|
|RUNS|range40-cumulative-15k-20261209의 cache와 B0 predictions|
|RUNS|b0-40m-rd-gp-30m-15k-20261209의 models, selectors, predictions, selection, truth|
|RUNS|pooled30-replay20k-s15k-20261210의 GP3 models, selectors, predictions, truth|
|RUNS|pooled30-extra-r4-tn10k-20261210의 cache, predictions, selection, truth|
|OUTPUTS|위 네 실행명의 하이픈을 밑줄로 바꾼 폴더 안의 locked 프로토콜과 원장|
|OUTPUTS|transition_night_10k_20261210의 후보 명세|
|CURVE 저장소|[이전 실험 코드](../../../scripts/experiments/disagreement_20261219/), [이전 대조 결과](../disagreement-20261219/results/), 28열 배포 번들의 원본 환경·순서·정책|

`WORK`의 상위 폴더에 `disagreement_20261219/selections`가 있으면 이전 CUM 4개 구성의 순위와 예측까지 대조한다. 이번 실행에서는 이 자료가 있었다. 없어도 보관된 28열의 원본 순서와 기존 4개 구성의 결과표를 검증한다.

## 전체 재현

이 명령은 실행마다 새 경로를 만든다. PYTHON은 필요한 패키지가 설치된 환경의 인터프리터로 설정한다. 이전 출력 보존을 위해 같은 디렉터리에 결과를 덮어쓰지 않는다.

```bash
export RUNS="${RUNS:-${ML_OUTPUT_ROOT:?set RUNS to the experiment volume}}"
export OUTPUTS=../outputs
export PYTHON="${PYTHON:-python3}"
export WORK="$(mktemp -d "$OUTPUTS/quality_inputs_replay_XXXXXX")"
export REPORT="$WORK/report"
bash scripts/experiments/quality_inputs_20261219/reproduce.sh
```

개발 140+258+238개 실험과 68개 도로 검증에는 각각 동일한 적합·보정 표본을 사용한다. 무거운 추출은 단계별로도 실행할 수 있다. [추출 명령](../../../scripts/experiments/quality_inputs_20261219/extract.sh)의 `--stage dev`, `--stage main`, `--stage extra`는 차례대로 개발 세 부모, CUM, GP3와 TN을 처리한다. 한 번의 실행에서 세 단계가 이어지도록 `--stage all`을 사용할 수도 있다. 이때 개발이 끝나면 CPU 탐색과 다른 자료의 레이블 없는 GPU 추출을 동시에 진행할 수 있다. 측정 시간에는 병행 부하가 작용할 수 있다.

각 단계는 코드, 체크포인트, 적합 명세, 순서, 보정값과 특징 파일의 무결성을 확인한다. 재현의 핵심은 `plan.json`의 columns, `results/selections.csv`의 review_sha256, `results/performance.csv`의 집계다. 실행 시간과 압축 파일의 바이트열은 환경마다 달라질 수 있다.

## GPU 없이 검사

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src:scripts/experiments/quality_inputs_20261219:scripts/experiments/disagreement_20261219
python3 -m pytest -q -p no:cacheprovider \
  scripts/experiments/quality_inputs_20261219/test_inputs.py \
  scripts/experiments/disagreement_20261219/test_experiment.py
```

[실험용 추출기](../../../scripts/experiments/quality_inputs_20261219/single20.py)는 일반 추론 입력과 원래 노면표시 로짓을 바로 받아 20개 값만 반환한다. [저장 및 재검증](../../../scripts/experiments/quality_inputs_20261219/export20.py)은 `WORK/experimental_gp20/{B0,GP1,GP2,GP3}/`에 gp.npz, calibration.npz와 offline.json을 따로 만든다. 연구용 모델은 해당 부모와만 쌍을 이룬다. GP3는 추가 시험에 사용한 POOL의 부모다. 현재 배포된 GP3 번들과 서로 바꿔 쓰면 안 된다.

[성능 측정](../../../scripts/experiments/quality_inputs_20261219/benchmark.py)은 부모별 적합 자료 첫 128장에 대해 단독 추출기와 대규모 탐색용 추출기의 결과를 대조한다. GPU에 올려 둔 입력에 대해 워밍업 6회 후 동기화한 64회의 중앙값과 95백분위를 남긴다. batch 1·8의 단위는 **배치당 ms**다. net은 인지모델만, features는 기존 로짓에서 20열 계산과 CPU 전송까지, combined는 두 작업을 묶은 시간이다. 디코딩·입력 전송·환경 군집 계산·GP·녹화 시간은 제외했다. extraction.csv의 전체 탐색 시간에는 변형 추론 3회와 중간값 441개, 마스크 대조용 연산이 포함된다. 운영용 단일 추론 비용과 구분한다.

## 보조 시험과 기존 측정값 재사용

고정 시험에서는 `RUNS`의 동일한 은행 내 fixed_test 예측·표적과 `OUTPUTS/lane_gt_40m_20261209/gp/*.npz`가 추가로 필요하다. 먼저 [고정 평가용 환경 정보](../gp22-20261219/METHODS.md)를 준비한다. 기존 ids와 review_threshold는 복원된 기준을 대조할 때 쓴다. 주 실험 55,000장과 분리해 2,160장에 대한 네 부모의 예측과 목록 60개를 확정한다. 17열·20열·22열을 다시 로드해 고정 시험에서도 원래 순위와 대조한다.

이번 실행의 비공개 측정값은 CURVE 저장소 기준 `../outputs/quality_inputs_20261219/features/`에 있다. 추출을 건너뛰고 적합, 개발 후보 선택, 검수 목록, 성능표와 그림을 새 경로에 만들려면 위 환경에서 다음과 같이 실행한다. GPU 시간은 보관된 측정값을 읽는다. 기존 캐시와 원본 실행 볼륨은 유지해야 한다.

```bash
export CACHED_FEATURES="$OUTPUTS/quality_inputs_20261219/features"
export WORK="$(mktemp -d "$OUTPUTS/quality_inputs_verify_XXXXXX")"
export REPORT="$WORK/report"
bash scripts/experiments/quality_inputs_20261219/reproduce.sh
```

실험 GP 파일은 이번 실행에서 `../outputs/quality_inputs_20261219/experimental_gp20/`, `experimental_gp17/`, `experimental_gp22/` 아래에 부모별로 보관했다. 17열은 `without_lane_contrast(x20)`, 22열은 `np.column_stack((x20, nf))`로 생성한다. nf는 2열 배열이며 [기존 축소·양자화 규칙](../disagreement-20261219/METHODS.md)으로 계산한 N, F다. 22열 저장본은 1회 추론 방식이다. 추출기나 표준화만 교체하고 다른 GP의 가중치를 재사용할 수 없다.

## 20열 계산 예시

저장 코드와 같은 Python 경로에서 `x`는 기존 모델에 넣은 0~1 범위 RGB 텐서이고, `marking`은 같은 추론의 노면표시 로짓이다. 모양은 각각 B×3×384×640과 B×4×384×640이다. `checkpoint_sha256`은 실제로 사용한 인지 가중치의 해시다. `gp_path`에는 그 부모의 실험 GP 파일을 지정한다.

```python
from measurements import regions
from single20 import extract, SPEC
from designs import expand
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP

profile = SpatialProfile.load()
masks = regions(profile, x.device)
gp = SpatialQualityGP.load(gp_path)
assert str(gp.checkpoint_sha256_) == checkpoint_sha256
assert str(gp.regions_sha256_) == profile.regions_sha256
assert gp.feature_names_.tolist() == list(expand(SPEC))
x20 = extract(x, marking, masks)
pred = gp.predict_mean(x20)
iou = pred[:, 0].clip(0, 1)
spatial = pred[:, 1:]
```

영역 마스크 생성과 GP 로드는 한 번만 하면 된다. 검수 시에는 [원래 choose 함수](../../../scripts/experiments/disagreement_20261219/study.py)의 입력으로 프레임 ID, iou, spatial, 해당 GP의 calibration.npz 안의 reference, 원래 환경군 번호와 검수량을 전달한다. 공간 오류 출력은 정렬 전 0~1로 자르지 않는다. 이 예시는 실험 전용이다.

## 보관된 결과와 대조

측정값을 재사용하는 CPU 재현에서는 아래와 같이 개발 결과, 순위, 검수 ID, 평가 지표와 모델 저장본의 해시를 확인할 수 있다. `timings.csv`에서는 시간 열만 제외한다. 새 GPU 추출에서는 하드웨어·라이브러리와 타이밍이 달라질 수 있어 이 바이트 단위 검사를 그대로 적용하지 않는다.

```bash
export PYTHONPATH=src:scripts/experiments/quality_inputs_20261219:scripts/experiments/disagreement_20261219
"$PYTHON" scripts/experiments/quality_inputs_20261219/verify_replay.py \
  docs/experiments/quality-inputs-20261219 "$REPORT"
```
