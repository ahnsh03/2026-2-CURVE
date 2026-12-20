# B2 · 4단위 실행과 검산

[4단위 결과](../../../docs/experiments/b2-review/README.md) · [모델 식별표](../../../config/b2_models.json) · [이전 학습](../b1_30m/README.md)

## 모델 구분

- B2-5C는 30 m, 5클래스, 주간 여섯 조건에서 19,998장으로 학습한 인지모델이다. B2-GP22는 그 예측에 맞춘 22열 GP다. 대조군 B1-4C와 B1-5C를 보존한다.
- 원본 폴더와 체크포인트, 재현용 설정, 원장 JSON은 저장 당시의 `B1-C5`를 쓴다. [표기 변환기](alias_tables.py)는 이전 학습의 모델명과 두 해시를 확인한 뒤 비교용 CSV에 B2를 표시한다. 원장과 출력 경로를 분리한다.

```bash
python3 alias_tables.py "$CONTROL_REPORT" "$DISPLAY_TABLES"
```

## 재현 순서

이 디렉터리에서 실행한다. 이전 학습과 같은 PyTorch·CUDA 환경에서 저장소의 `src`와 `scripts/experiments` 아래의 `b2_review`, `b1_30m`, `quality_inputs_20261219`, `disagreement_20261219`, `iou_first_20261219`, `gp22_20261219` 디렉터리를 PYTHONPATH에 추가한다. 제어망 연결은 필요 없다. 모든 원본은 읽기 전용으로 마운트한다.

1. 호스트에서 [입력 분리](prepare_inputs.py)를 실행한다. RGB 캐시와 같은 파일시스템에 새 폴더를 사용한다. R1의 RGB와 통계, 보정 표본의 통계 및 순서 파일만 하드링크한다. `/input`에 이 폴더를 연결한다. 인지모델의 원본 디렉터리와 protocol.json을 `/runout` 아래에, 전용 joint_gp.npz, GP_cal.npz, calibration.json을 `/gp`에 둔다. R1 정답과 이전 채점 결과를 마운트하지 않는다.
2. 빈 `/work`를 사용해 [추론](infer.py)과 [선별 고정](lock_review.py)을 실행한다. 128장씩 저장한다. 재개할 때 코드·가중치·프레임 순서가 같은 블록만 사용한다. 선별이 끝나면 원본 sealed.json을 보존한다. 이미 고정한 목록을 덮어쓰지 않는다.
3. 별도 컨테이너에 동일한 `/work`, 30 m v2 정답을 `/labels`, R1.jsonl이 있는 디렉터리를 `/locked`로 연결한다. [채점](score_review.py)은 스크립트·목록·출력과 마스크 묶음의 SHA-256, 프레임 순서를 검사한다.
4. [주행 재생](replay.py)은 선택 실행이다. 기존 주행의 pairs.csv와 원본 JPEG를 [RGB 전용 폴더](prepare_drives.py)로 연결한다. 첫 단계와 같은 모델을 사용하고 주행 입력은 `/drives`, candidate_policy.json을 복사한 새 폴더는 `/work`로 마운트한다. 별도 임시 디렉터리에서 실제 EventOnlyMonitor와 ClipRecorder를 구동한다. 녹화된 JPEG의 해시를 확인한 후 임시 클립만 정리한다. 원본 주행과 판정 시계열을 보존한다.
5. [검산](report.py)은 호스트에서 실행한다. R1 원장과 동일한 순서의 이전 RGB 군집 목록을 참조해 ID와 그룹의 일치를 확인한다. 공개용 표에 프레임 ID와 절대 경로는 넣지 않는다.

```bash
# 호스트
python3 prepare_inputs.py "$CACHE" "$INPUT"
python3 prepare_drives.py "$DRIVE_RECORDS" "$WORK/drive_rgb"

# R1 정답을 분리한 추론 환경
python3 infer.py
python3 lock_review.py
python3 -m unittest -v test_b2_review

# 정답을 연결한 채점 환경
python3 score_review.py

# 호스트에서 녹화 재생을 준비한 후 재생 환경에서 실행
mkdir -p "$WORK/replay"
cp "$WORK/candidate_policy.json" "$WORK/replay/"
# 재생 환경의 /work에는 $WORK/replay를 연결
python3 replay.py

# 호스트
python3 report.py "$WORK" "$B2_GP_DIR" "$AGGREGATES" "$RGB_GROUPS/R1.npz"
```

## 비교 규칙

[순위 함수](review_rules.py)는 GP가 출력한 세 공간 점수의 원값에 근거리 1, 원거리 0.25, 상부·보닛 0.5를 적용하고, 조합별 보정셋 백분위를 다시 구한다. 화면 표시용으로 0~1 범위에 자른 값은 합산에 사용하지 않는다. 동점은 프레임 ID 오름차순, 무작위 시드는 8140이다. 순위 비교는 750장과 3,000장 각각 22가지다.

| 표의 표기 | 비교 내용 |
|---|---|
| rank | 공간 점수 백분위 순위 |
| gate | 추정 IoU가 외관 그룹 기준 미만인 후보 우선. 예산이 남으면 기준과 차이가 작은 순서로 보충 |
| all, near, far, off | 세 점수 전체, 근거리, 원거리, 상부·보닛. 조합명은 유지한 항목 |
| gate_fixed70, gate_lcb | 공통 기준 0.70, 추정 IoU에서 잠재 표준편차 1배 차감 |
| swap_info, swap_random | 기존 목록 끝 10%를 전체 목록 밖의 정보량 상위 또는 무작위 표본으로 대체 |

오프라인 정보량은 IoU 잠재분산을 관측 잡음 분산으로 나눈 값에 1을 더하고 자연로그를 취한 뒤 절반으로 계산한다. 연속 주행에서는 PlannedLabelHistory가 최근 최대 16개 요청을 조건으로 추가 정보량을 다시 구한다. 기존 배포의 전체 화면 IoU 로더를 수정하지 않는다. [통합 시험](test_b2_review.py)은 실험용 30 m GP의 수치 연산과 현행 JointReview의 점수·목록 연산을 비교한다.


## 주행 재생의 원본 대조

[재생 원장](replay.py)의 `sec`는 검수를 실행한 시각이다. 검수할 때는 앞서 버퍼에 들어온 원본을 사용할 수 있다. 같은 영상을 비교할 때는 `source_stamp`와 `source_sha256`으로 원본을 확인한다. `source_sec`는 해당 원본의 상대 시각이다. 이 열이 없는 이전 원장은 같은 입력 목록과 순서로 재생하고 기존 판정 행이 일치하는지 먼저 확인한다.
