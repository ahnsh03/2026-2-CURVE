# B2-5C와 B2-GP22 연구용 관찰기

[6단위 검증 결과](../../../docs/experiments/b2-review/drive.md) · [모델 식별표](../../../config/b2_models.json) · [진입·종료와 추가 검수 기준](candidate_policy.json)

## 팀 공유용 B2 시연

[B2-5C 가중치](../../../models/perception/b2-5c-30m-20261221/checkpoint.pt)와 [B2-GP22 가중치](../../../models/review/b2-gp22-30m-20261221/primary/joint_gp.npz)를 함께 쓴다. 원장에 기록된 `B1-C5`는 B2다. 26,001장으로 학습했던 이전 `B1-5C`와 구분한다. [기본 ROS 배포](../../../models/online/current.json)는 기존 GP3와 GP22를 유지한다.

[개발 환경](../../../docs/guides/개발환경.md)에서 Docker와 GPU 이미지를 준비하고 저장소 루트에서 실행한다. [실행 스크립트](worker.sh)는 기본적으로 로컬의 `ml-perception:rtx50-cu128` 이미지를 사용한다. 다른 로컬 이미지는 `B2_GPU_IMAGE`로 지정한다.

```bash
git submodule update --init third_party/TwinLiteNetPlus
bash scripts/experiments/b2_drive/worker.sh --example
```

[샘플 한 장](../../../models/examples/front.png)을 JPEG 품질 90으로 변환해 추론한다. RTX 5070 Ti로 확인한 추정 IoU는 약 0.704, 외관별 기준은 0.50, 검수 점수는 0이었다. 픽셀 수는 배경·흰 차선·황색 차선·정지선·노면 기호 순이다. 시뮬레이터 제어와 클립 저장은 하지 않는다.

## 재현 범위

공유용은 1,000개 보정 표본에서 근거리·원거리·상부 및 보닛의 GP 예측 원점수를 1, 0.25, 0.5로 가중합하고 오름차순으로 정렬한 [점수 분포](../../../models/review/b2-gp22-30m-20261221/primary/reference.json)를 사용한다. 프레임 ID·정답·주행 영상은 포함하지 않는다. 실험 원본과 보정 파일 형식이 달라 실행 묶음의 해시는 다르다. 이벤트 기록기는 해당 실행에서 받은 정책을 사용한다.

| 구성 | 실행 묶음 SHA-256 앞 12자리 | 입력 |
|---|---|---|
| 팀 공유용 시연 | `bf56e829dbbe` | 저장소의 가중치와 보정 점수 |
| 원본 실험 검산 | `8c075c993dde` | 원본 실험 디렉터리와 보정 원장 |

원본 실험에서 실행할 때만 `bash scripts/experiments/b2_drive/worker.sh "$B2_RUN"`을 사용한다. 해당 폴더에는 `protocol.json`, `B1-C5/{checkpoint.pt,complete.json}`, `gp22/{joint_gp.npz,GP_cal.npz,calibration.json}`이 필요하다.

## 연속 입력

인자 없이 실행하면 컨테이너는 네트워크 연결 없이 읽기 전용으로 추론을 수행한다. 호스트에서 1280×720 전방 JPEG를 아래처럼 보낼 수 있다.

```bash
python3 - "$JPEG" <<'PY' | bash scripts/experiments/b2_drive/worker.sh
import base64, json, pathlib, sys
data = pathlib.Path(sys.argv[1]).read_bytes()
print(json.dumps(["sample-1", "check", base64.b64encode(data).decode()]))
PY
```

[GPU 추론 코드](b2_worker.py)는 표준 입출력으로 한 줄에 한 건씩 처리한다. 출력은 `CURVE `로 시작하는 JSON 행이다. 첫 행은 모델·정책·버전 정보이고 다음 행부터 입력에 대응한다.

1. 입력은 `[source_id, session_id, jpeg_base64]`다. 이미지마다 고유한 ID를 쓰고 주행 세션을 분리한다. 22개 GP 특징 외에 외관 판정에 쓰는 통계도 전송하므로 전체 응답 열 수와 GP 차원은 다르다.
2. [기록기](../../../src/quality_estimation/event_monitor.py)에 첫 행의 컨텍스트와 recording_policy, exploration_policy, review_policy를 전달한다. 기록기가 수신한 JPEG와 응답의 ID·해시·실행 인스턴스가 일치해야 한다. [모니터](../../../src/quality_estimation/lane_hud.py)는 같은 응답에 포함된 5클래스 마스크를 사용한다.
3. 기록기가 클립 저장을 수락해 `next_label_commit()`이 반환한 표본만 `[source_id, session_id, null]`로 확인한다. 응답은 `label_commit_finished()`에 전달한다. 이는 향후 확보할 라벨과의 상관을 고려하는 절차다. 정답이나 가중치를 변경하지 않는다.
4. 기존 주행 서비스와 별도 프로세스다. [기본 ROS 실행](../../../docs/guides/온라인_녹화_실행.md)은 배포 모델을 그대로 사용한다. 가중치, 외관 군집, 보정 파일, 정책, 특징 순서 및 표적의 지문이 바뀌면 연구용 워커가 실행을 중단한다.
