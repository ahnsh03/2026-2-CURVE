# B1 · 30 m 노면표시 학습 마스크

[검증 요약](../../../docs/experiments/b1-30m/README.md) · [이전 15K 실험](../../../docs/experiments/study-index/README.md)

B0의 학습 목록과 카메라별 전처리를 보존하고, 노면표시의 학습 범위와 평가 범위를 분리한다. 1단위에서 마스크를 검증하고, 아래 2~3단위에서 인지모델 학습과 GP 재적합을 수행한다. 온라인 배포는 유지한다.

## 입력과 저장 규약

- 기존 15K 30 m 실험의 고정 목록·체크섬, GP22의 B0 적합 ID와 보정 ID, 40 m 릴리스 원장·카메라 배치·팔레트가 필요하다. 원본 RGB·교정 Semantic·Depth는 파일 해시를 재검사한다. 에셋 경로는 작업자의 환경 변수로만 전달한다.
- 현행 `b1-side-radius-v2`는 [전방 광축 깊이](masks.py)와 [측면 차량 기준 반경](side_radius.py)을 구분한다. 전방은 8비트 Depth 1~76을 포함한다. 측면은 광축 깊이 `d × 100 / 255`와 픽셀 좌표, 수평 화각, 장착 자세·위치로 차량 좌표를 복원한다. `d > 0`이고 `x² + y² ≤ 900 m²`인 점을 유지한다. 차량 기준점 뒤쪽도 포함한다. 거리 필터를 적용한 뒤 4클래스 대조군에서만 기호를 배경으로 합친다.
- 기존 주행가능영역 ID 및 유효 마스크, GP 공간 표적의 가시성 보조 마스크는 기존 30 m 캐시와 동일하다. RGB는 원래의 캐시와 ID로 연결하며 복제하지 않는다.
- 역할마다 128장 단위 ZIP에 원본 해상도 `train.png`(0~4, 무시 255)와 `eval_valid.png`(유효 255), `grid.z`, `frames.jsonl`을 저장한다. 평가 GT는 유효한 곳의 학습 GT만 사용한다. 각 파일명 앞에는 묶음 내 순번이 붙는다.
- `grid.z`는 zlib으로 압축한 uint8 [6,384,640]이다. 순서대로 노면표시 ID, 학습 유효, 평가 유효, 주행가능영역 ID, 주행가능영역 유효, 가시 차선이다. 플래그는 0 또는 1이다. 손실 함수에 넘길 때 무효 위치의 클래스 값은 0으로 채우고 반드시 해당 유효 마스크를 함께 전달한다. 이전 2비트 마스크로 디코딩하면 안 된다.
- [로더](inputs.py)의 `read_input`은 선택 목록의 위치와 원래 RGB 위치를 구분한다. 특히 GP 적합·보정의 순서가 원래 후보 순서와 다르다. 기본 로더는 `_SUCCESS`와 체크섬이 있는 결과만 연다. `audit_only`는 최초 GPU 검사에만 쓴다.

## 재현 순서

저장소 루트에서 실행한다. Python 3.11 이상, NumPy, OpenCV, Pillow, DejaVu Sans가 필요하며 검수 PDF에는 PyMuPDF를 사용한다. Windows 드라이브를 WSL에서 읽을 때는 `READER=py.exe`와 Windows 형식의 `ARCHIVE`를 사용한다. Linux 원본은 `READER=python3`으로 연다. 아래 절차는 검증이 완료된 기존 v1을 부모로 사용한다. `PARENT`와 새 `DEST`는 하드링크를 지원하는 같은 볼륨에 서로 다른 경로로 둔다. 별도 `WORK`를 지정한다.

```bash
set -eu
code=scripts/experiments/b1_30m
mkdir -p "$WORK"
args=(--outputs "$OUTPUTS" --runs "$RUNS" --work "$WORK" --archive "$ARCHIVE" --reader "$READER")
cp "$PARENT_WORK/pilot.json" "$WORK/pilot.json"
python3 "$code/side_radius.py" "${args[@]}" --parent "$PARENT" --destination "$DEST"
python3 "$code/radius_report.py" "$PARENT" "$DEST" "$WORK"
python3 "$code/preview.py" "${args[@]}" --radius-root "$DEST"
python3 "$code/book.py" "$WORK"
python3 "$code/audit.py" "${args[@]}" --destination "$DEST"
python3 "$code/reference.py" "${args[@]}" --destination "$DEST"
```

동일한 입력과 코드에서 중단된 생성은 같은 명령으로 재개한다. 이미 완성된 ZIP은 체크섬과 ID를 대조한다. 프로토콜이나 생성 코드가 달라지면 새 목적지를 지정한다. 시험과 R1의 GT는 학습·GP 적합·선별 입력으로 사용하지 않는다.

GPU 검사에는 프로젝트의 TwinLiteNet+ 서브모듈과 PyTorch 환경이 필요하다. 아래 명령은 리눅스 또는 해당 경로가 마운트된 컨테이너에서 실행한다. `gpu_check.py`는 임의 초기화한 두 모델의 메모리 내 저장·복원과 출력 기울기만 확인한다.

```bash
export PYTHONPATH="$PWD/src:$PWD/ros/src/data_collection/src:$PWD/tests:$PWD/$code"
python3 -m unittest -v test_b1 test_perception_adaptation test_adaptation_objective test_adaptation_cache test_public_perception_release
python3 "$code/gpu_check.py" "$DEST" "$RUNS/range40-cumulative-15k-20261209/cache" \
  "$OUTPUTS/range40_cumulative_15k_20261209/locked/B0.jsonl" > "$WORK/gpu.json"
python3 "$code/seal.py" "$WORK" "$DEST"
```

`support.csv`는 클래스별 원본·거리 적용 후·학습 격자 지원량이다. `audit.json`은 전수 재검사와 전방 ROI별 유효 비율, `reference.json`은 원본 독립 재계산 대상, `gpu.json`은 실제 마스크 손실 검사를 기록한다.

[반경 대조](radius_report.py)는 전방 8,667장의 파일 내용과 삼중 카메라 짝을 확인하고 `radius_summary.json`을 작성한다. 기본 목록은 B0와 동일한 `b0_same.jsonl`이다. 시각을 명시한 7개 세션만 필요할 때는 `recorded_11_17.jsonl`을 쓴다. 두 목록 모두 `read_input`에 각 행의 원래 `position`을 전달한다. 부분집합 순번을 사용하면 마스크와 RGB가 어긋난다.

### v1 부모를 처음부터 복원하는 경우

별도 작업·저장 경로를 지정한다. 위의 `cp`부터 `preview.py`까지를 `python3 "$code/pilot.py" "${args[@]}"`, `python3 "$code/preview.py" "${args[@]}"`, `python3 "$code/build.py" "${args[@]}" --destination "$DEST"` 순으로 교체한다. PDF·전수 검증·GPU·봉인을 마치고 v1의 `WORK`와 `DEST`를 각각 `PARENT_WORK`와 `PARENT`로 사용한다. v1은 측면까지 전방 광축 투영으로 판정했던 비교 이력이다. 이미 완성한 v1 또는 연결된 전방 전용 ZIP은 직접 편집하지 않는다.

## 2단위 학습과 평가

[두 모델 실행기](train_pair.py)는 기존 B0 학습 일정을 재현한다. v2의 기본 26,001장만 사용한다. 순번이 고정된 80,000개 입력을 두 모델이 공유한다. 작업 디렉토리는 이 코드 폴더이며 프로젝트의 src와 외부 모델 로더를 PYTHONPATH에 둔다. 1단위에서 검사한 라이브러리와 동일한 GPU 환경을 사용한다.

| 컨테이너 경로 | 내용 |
|---|---|
| `/labels`, `/views` | 봉인한 측면 반경 v2 마스크와 검증 작업 폴더 |
| `/rgb`, `/locked` | 기존 B0 RGB 캐시와 40 m 연구의 고정 목록 |
| `/b0`, `/old_metrics` | B0 가중치와 완료 기록, 기존의 30 m 평가 결과 |
| `/runout` | 새 실험 전용 쓰기 볼륨 |
| `/road.csv` | 별도 도로 진단을 수행할 때만 필요한 1,963장 목록 |

```bash
python3 -m unittest -v test_b1 test_pair
python3 paired_inputs.py
python3 -u train_pair.py
python3 -u eval_pair.py B0 B1-4C B1-5C
```

- [입력기](paired_inputs.py)는 B0 순번, RGB 블록 ID와 봉인한 ZIP 해시를 확인한다. 기존 RGB 캐시를 읽기 전용으로 공유하고 압축된 격자를 메모리에 둔다. 처음에는 4클래스, 그다음 5클래스를 각각 무작위 초기화한다. 마지막 출력 블록 외의 초기 파라미터 해시가 같아야 한다.
- 재실행하면 완료 결과를 검증하고 건너뛴다. 중단된 경우 500스텝 주기의 가중치, 옵티마이저, 난수 상태를 복구한다. 같은 폴더에 서로 다른 프로토콜과 두 개의 학습 프로세스를 허용하지 않는다. 최종 `checkpoint.pt`만 평가한다.
- [평가기](eval_pair.py)는 배치 8, FP32로 네트워크의 두 출력을 얻는다. 원래 출력 격자의 예측을 128장 단위로 압축한다. 낮은 3비트는 노면표시 ID, 다음 1비트는 주행가능영역 예측이다. 5클래스의 기호를 4클래스 예측에 억지로 대응시키지 않는다. [집계 기준](pair_metrics.py)은 정지선 양성이 없는 시험에서 정지선 IoU와 재현율을 비워 둔다.
- [별도 도로 입력](road_inputs.py)은 1단위 보조 진단 목록에 있는 정확한 프레임 ID를 사용한다. 과거 R2·R3 세션과 겹치지만 그 캐시에 없는 720장도 있다. 따라서 원본 RGB·Depth·교정 Semantic으로 모두 재구성한 뒤 공통 1,243장을 캐시와 대조한다. 세션만으로 RGB와 마스크를 연결하지 않는다.
- [보조 평가](stop_check.py)와 다음 집계는 이 실험의 3개 모델과 3개 자료를 검산한다. 정지선 보조 진단은 고정 시험의 점수에 합산하지 않는다. 도로 입력 재구성은 원본 저장 볼륨에 접근 가능한 호스트에서 1단계의 인자를 다시 사용한다.

```bash
# 저장소 루트, 원본을 읽을 수 있는 호스트
python3 "$code/road_inputs.py" "${args[@]}" --list "$ROAD_CSV" --destination "$RUN_DIR/road_inputs"
# 학습 컨테이너의 코드 폴더
python3 stop_check.py
# 저장소 루트, 검산 호스트
python3 "$code/pair_report.py" "$RUN_DIR" "$REPORT_DIR"
python3 "$code/check_predictions.py" "$RUN_DIR" "$DEST" "$REPORT_DIR/verified_maps.json"
```

[최종 집계](pair_report.py)는 같은 프레임 ID·순서·분모·가중치 해시와 학습 이력을 검사한다. [독립 검산](check_predictions.py)은 저장된 출력으로 각 프레임의 혼동행렬을 만들고 GPU에서 기록한 TP·FP·FN과 대조한다.

## 2.5단위 · 촬영 환경과 클래스 빈도 조정

[실험 결과](../../../docs/experiments/b1-30m/control/README.md)의 모델명은 **B2**다. 원본 복원 시 폴더명과 체크포인트 키 `B1-C5`를 유지한다. [명칭과 체크섬](../../../config/b2_models.json) 및 [4단위 실행법](../b2_review/README.md)을 참고한다. 위 2단위의 폴더는 읽기 전용으로 둔다. 새 학습에는 기존의 5클래스 체크포인트를 불러오지 않는다.

- [학습 목록](control_data.py)은 v2의 `recorded_11_17.jsonl` 중 11·13·15시 7,005장과 기존 촬영 자료 원장 `B0_optional_extension.csv.gz`의 12,993장을 사용한다. 여섯 조건을 각각 1,111시점으로 맞추고 세 카메라가 모두 있는지 확인한다. 원본 시간 미확인 자료와 17시 자료를 제외한다.
- 두 입력 목록의 해시, 원본 RGB·Semantic·Depth, 기존 분할과의 세션·픽셀 중복을 검사한다. 추가 촬영분의 RGB와 학습 격자만 128장씩 캐시한다. 이 추가 격자는 학습용이다. 마지막 평면은 비워 두며 GP의 가시성 정답에 사용하지 않는다.
- [학습기](train_control.py)는 매 배치에 여섯 조건에서 한 장씩 넣는다. 정지선과 노면 기호가 각각 100픽셀 이상인 장면을 추가로 한 장씩 배정한다. 각 조건의 표본을 섞고 소진하면 다시 섞는다. 여덟 장 안에 같은 이미지가 두 번 들어가지 않는다.
- 노면표시의 Tversky α는 0.6이다. 클래스 순서는 배경·흰 차선·황색 차선·정지선·노면 기호다. 기존 손실의 가중치는 `[0.5, 1, 1, 2, 1.5]`이고, 같은 유효 마스크로 가중 교차 엔트로피 `[0.15, 1, 1, 4, 2]`의 0.3배를 더한다. 인지모델은 10,000스텝 최종본 한 개만 사용한다.

호스트에서 아래 명령을 실행한다. `OUTPUTS`에 위에서 사용한 B1 원장 및 마스크 생성 기록, `range40_15000_session_plan_20261209`의 위치·세션 원장, 30 m 연구의 원본 목록과 원본 색인이 필요하다. `WORK`와 `RUN_DIR`은 이번 단계의 작업 폴더와 결과 볼륨이다.

```bash
code=scripts/experiments/b1_30m
mkdir -p "$WORK" "$RUN_DIR"
python3 "$code/control_data.py" --work "$WORK" --outputs "$OUTPUTS" --runs "$RUNS" \
  --archive "$ARCHIVE" --reader "$READER" --destination "$RUN_DIR"
```

## 3단위 · 22열 GP 재적합과 평가

2단위 마운트에 아래 항목을 추가한다. `/runout`은 이번 `RUN_DIR`, `/work`는 이번 `WORK`에 연결한다. 실험 코드가 `/code`에 있다고 가정한다.

| 위치 | 용도 |
|---|---|
| `/previous` | 2단위의 보조 도로 입력과 이전 결과 폴더, 읽기 전용 |
| `/reserve` | 원래 30 m 연구의 `cache/GP_fit`, 읽기 전용 |
| `/work` | 학습 목록, 검산 결과, 집계 파일 |
| `/runout` | 추가 카메라 캐시, 순번, 가중치, 평가와 GP |

```bash
cd /code/scripts/experiments/b1_30m
export PYTHONPATH="$PWD:$PWD/../quality_inputs_20261219:$PWD/../disagreement_20261219:/code/src:/code/ros/src/data_collection/src:/code/tests"
python3 -m unittest test_b1 test_pair test_control test_joint_stream_review test_spatial_gp
python3 -u train_control.py
python3 -u eval_control.py
```

[평가 실행기](eval_control.py)는 주간 검증과 고정 시험의 클래스 예측을 저장하고 보조 도로의 정지선을 별도로 평가한다. [검산기](check_predictions.py)가 다시 세는 픽셀 수에는 유효 영역 밖 배경 오검출도 별도 항목으로 포함된다.

[GP 적합기](control_gp.py)는 [22열 추출기](../../../src/quality_estimation/gp22_features.py)를 `marking_classes=5`로 호출한다. 기본값은 4로 유지된다. 5개 로짓 전체에 softmax를 적용하고 두 차선의 확률만 합한다. 마스크는 클래스별 최대 로짓에서 결정한다. GT를 보지 않고 입력 특징을 만든다. 30 m 차선 IoU와 [기존 공간 표적](../disagreement_20261219/study.py)은 별도로 다시 계산한다. 공간 판정이 모호한 적합 ID는 제외하고 같은 적합 목록의 미사용 실측 자료 중 적격인 순서대로 부족한 장수를 채운다. 사용한 ID와 제외 ID 모두 `gp22/GP_fit.npz`에 기록한다.

[공통 GP 설정](../../../config/curve_offline_gp.json)을 사용한다. 별도 보정셋에서 실제 IoU와 0~1로 자른 GP 평균의 차이를 관측 잡음까지 포함한 예측 표준편차로 나눈다. 보정 잔차의 5·95분위수를 새 장면의 표준편차와 곱하고 예측 평균에 더한 뒤 양 끝을 0~1로 자른다. 고정 시험의 구간 포함률과 평균 폭을 함께 보고한다. 공간별 GP 출력의 순위 성능은 유효 표본에서 계산한다. 녹화 기준과 온라인 묶음은 변경하지 않는다.

마지막으로 호스트에서 아래 명령을 실행한다. `PAIR_DIR`은 2단위 학습 폴더다.

```bash
python3 "$code/control_audit.py" "$RUN_DIR" "$WORK" "$OUTPUTS/range40_15000_session_plan_20261209"
python3 "$code/control_report.py" "$RUN_DIR" "$WORK" "$PAIR_DIR"
```

[표본 점검](control_audit.py)은 좌표가 있는 촬영 시점과 환경·클래스별 실제 학습 횟수를 확인한다. [최종 집계](control_report.py)는 네 모델의 프레임 순서와 픽셀 수, GP·인지모델의 체크포인트 연결과 90% 구간 포함률을 검산한다. 적합·보정·시험별 배열에는 원본 ID가 있으므로 로컬에서만 보관한다.

보정셋의 시간대 편중에 대한 [추가 진단](calibration_balance.py)은 주 실험의 가중치와 구간을 그대로 두고 별도로 실행한다. 18개 환경을 동일 가중치로 집계한 보정 잔차 분포에서 두 분위수를 얻은 뒤 시험셋 포함률을 비교한다.

```bash
python3 "$code/calibration_balance.py" "$RUN_DIR/gp22" "$OUTPUTS/range40_cumulative_15k_20261209/locked" "$WORK/calibration_balance.json"
```
