# B0 시연용 GP와 모니터

`15000-30M-BASE`의 전방 카메라 출력을 검수하는 별도 실험이다. [가중치 원장](../../../docs/experiments/study-index/weights.csv)의 B0는 40 m 라벨로 처음부터 학습했다. GP의 IoU와 오류 정답에는 30 m 유효 영역을 적용한다. 기존 배포 모델과 실행 명세는 그대로 둔다.

## GP 적합과 검증

저장소 루트에서 [GP22 실험](../gp22_20261219/)과 같은 입력을 준비한다. `RUNS`는 실험 볼륨의 runs 폴더, `OUTPUTS`는 로컬 실험 출력의 상위 폴더다. GP22의 기존 적합 표본 목록, 특징, 30 m 정답, 고정 시험 예측이 필요하다. `DEST`에는 새 출력 경로를 준다.

```bash
E=scripts/experiments
export PYTHONPATH="$E/gp22_20261219:$E/iou_first_20261219:src:ros/src/data_collection/src:$E/quality_inputs_20261219:$E/disagreement_20261219:$E/b0_demo_20261220"
OPENBLAS_NUM_THREADS=3 python3 "$E/b0_demo_20261220/refit.py" \
  --runs "$RUNS" --outputs "$OUTPUTS" --destination "$DEST"
```

[적합 코드](refit.py)는 합성 변형을 제외하고 기존 B0 GP22의 1,912장을 같은 순서로 읽는다. 별도 보정 1,000장과 세션이 겹치면 중단한다. 가중치, 보정 평균, 고정 시험 예측을 대조하고 요약을 `validation.json`에 쓴다. [전용 로더](b0_review.py)는 B0 학습 출처 및 30 m 표적 이름을 유지하며 온라인의 순위 계산식을 재사용한다.

## 실시간 화면

- [GPU 실행기](worker.py)는 체크포인트와 학습 영수증이 있는 B0 폴더, 적합한 번들의 primary 폴더를 순서대로 받는다. 표준 입력으로 한 줄에 [프레임 ID, 세션 ID, Base64 JPEG]를 받고 JSON 응답을 출력한다. 마지막 값이 비어 있으면 이미 저장한 프레임을 탐색 이력에 등록한다.
- [모니터](hud.py)는 같은 ID의 카메라 JPEG와 예측을 결합한다. 30 m 예상 IoU와 보정 구간, 환경별 기준, 검수 우선도, 실제 이벤트 기록 상태를 표시한다. 차선은 원본 중 근거리와 원거리 도로 영역에만 겹쳐 보인다.
- GP 오류 점수는 화면에서만 0~1로 제한한다. 녹화 판정에는 기존 가중치 1, 0.25, 0.5로 계산한 원 점수의 보정 순위를 쓴다. 추정 IoU가 환경 기준 이상이면 우선도는 0이다. 실제 시작·종료는 [이벤트 기록기](../../../src/quality_estimation/event_monitor.py)가 결정한다.
- Raw lane px는 640×360 전체 예측 격자에서 해당 영역의 흰색·황색 예측 수다. 전방 거리나 GT에 따른 필터가 없다. 가령 먼 하늘에 예측이 많아도 30 m 범위의 오류 점수는 작을 수 있다. 두 지표를 같은 범위로 해석하지 않는다.

주행 제어와 Windows 창 녹화는 로컬 실험 어댑터에서 수행한다. 위 모듈은 차량 명령을 보내지 않는다.
