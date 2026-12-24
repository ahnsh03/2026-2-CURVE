# B2-5C와 B2-GP22 연구용 관찰기

[9A~9D 및 10·12단계 최적화 결과와 측정 조건](../../../docs/experiments/b2-review/runtime/README.md) · [6단위 검증 결과](../../../docs/experiments/b2-review/drive.md) · [모델 식별표](../../../config/b2_models.json) · [진입·종료와 추가 검수 기준](candidate_policy.json)

## 팀 공유용 B2 시연

[B2-5C 가중치](../../../models/perception/b2-5c-30m-20261221/checkpoint.pt)와 [B2-GP22 가중치](../../../models/review/b2-gp22-30m-20261221/primary/joint_gp.npz)를 함께 쓴다. 원장에 기록된 `B1-C5`는 B2다. 26,001장으로 학습했던 이전 `B1-5C`와 구분한다. [기본 ROS 배포](../../../models/online/current.json)는 기존 GP3와 GP22를 유지한다.

[개발 환경](../../../docs/guides/개발환경.md)에서 Docker와 GPU 이미지를 준비하고 아래 예시는 저장소 루트에서 실행한다. 다른 폴더에서 스크립트를 호출해도 저장소와 기본 정책은 스크립트 위치에서 찾는다. [실행 스크립트](worker.sh)는 기본적으로 로컬의 `ml-perception:rtx50-cu128` 이미지를 사용한다. 다른 로컬 이미지는 `B2_GPU_IMAGE`로 지정한다.

```bash
git submodule update --init third_party/TwinLiteNetPlus
bash scripts/experiments/b2_drive/worker.sh --example
```

[샘플 한 장](../../../models/examples/front.png)을 JPEG 품질 90으로 변환해 추론한다. RTX 5070 Ti로 확인한 추정 IoU는 약 0.704, 외관별 기준은 0.50, 검수 점수는 0이었다. 픽셀 수는 배경·흰 차선·황색 차선·정지선·노면 기호 순이다. 시뮬레이터 제어와 클립 저장은 하지 않는다.

### B2 단건 추론과 저장 확인

- [입력 특징](b2_features.py)은 기존 30 m GP22의 22열과 같은 순서를 유지한다. 환경 분류에 필요한 보닛·상단 좌우의 RGB 통계 12개만 계산한다. GPU에서 클래스 다섯 개를 모두 정규화하고 흰색·황색만 차선에 포함한다.
- [CUDA Graph](b2_runtime.py)는 고정 크기 단건 추론에서 인지모델 실행 순서를 재사용한다. 첫 요청 때 일반 실행과 두 출력 텐서를 비교한다. 성공하면 표준 오류에 `B2 CUDA Graph verified`를 남긴다. 캡처를 지원하지 않거나 값이 다르면 해당 세션은 일반 실행을 유지한다. 비교할 때는 아래 실행 명령 앞에 `B2_CUDA_GRAPH=0`을 붙인다. 워커는 요청을 하나씩 처리하고 현재 결과를 모두 소비한 뒤 다음 원본을 받는다.
- 녹화 확인용으로 최근 512건의 22열을 세션과 원본 ID에 연결한다. 같은 원본을 중복 확인하거나 기한이 지났으면 `recorded_anchor_committed=false`로 응답한다. `failed_acquisition_commits`와 `review/acquisition_commits.jsonl`을 확인한다. 조건부 정보량에 반영하는 최근 검수 대상은 최대 16개다.

## Camera-1을 20 Hz로 받는 B2 연구용 모니터

[관찰기](monitor.py)는 B2-5C 30 m와 B2-GP22를 예열하고 ROS의 전방 JPEG만 구독한다. 화면과 판정에 같은 원본·마스크·점수를 쓴다. 기본 배포 설정과 주행 제어는 유지된다. 기존 [ROS 연결 절차](../../../docs/guides/온라인_녹화_실행.md)에서 브리지와 Camera-1을 준비한다. 이미 실행 중인 브리지는 그대로 쓴다.

1. F3에서 Camera-1 주기를 0.05초로 맞춘다. [단일 카메라 예시](../../../config/morai/b2_camera20.json)는 1280×720, FOV 90°, JPEG 90, ROS 1, `/image_jpeg/compressed`, frame ID `Camera-1`이다. 다른 센서를 함께 쓰면 전체 센서 목록을 덮어쓰지 않도록 카메라 항목만 수정한다. 모니터는 센서 주기를 원격 변경하지 않는다.
2. 호스트에서 OpenCV·NumPy·Pillow를 사용할 수 있는 Python과 로컬 GPU·ROS 이미지를 준비한다. 기본 ROS 컨테이너는 `data-flywheel-monitor`다. 다른 브리지에는 `--ros-container 이름`을 쓴다. 별도 구독기가 해당 컨테이너의 네트워크를 공유한다.
3. 저장소 루트에서 아래 명령으로 시작한다. 출력 상위 폴더는 저장소 밖에 둔다. 각 실행은 고유한 하위 폴더를 만든다.

```bash
source config/local.env
python3 -B scripts/experiments/b2_drive/monitor.py --output "${ML_SHADOW_ROOT:?}/b2"
```

[로컬 화면](http://127.0.0.1:8766/)에서 D 키로 상세 모드를 전환한다. [상태](http://127.0.0.1:8766/state)에서 수신 및 채점 빈도, 입력 만료, 메모리 버퍼 조기 제거와 저장 제한을 확인한다. 기본 시계는 ROS 구독기 수신 시각이다. 카메라 헤더와 호스트 시각이 동기화됐을 때만 `--sync-clock`을 쓴다. 화면의 AGE는 생성 시점 기준이다. 브라우저에 표시될 때까지 걸리는 시간은 별도 측정한다.

### 수신, 추론과 화면 주기

- 기본값 `--cadence arrival`은 [원본 수와 수신 시각](b2_cadence.py)으로 한 장을 고른다. 첫 원본은 바로 처리한다. 이후 100 ms 주기로 새 원본 두 장이 도착하면 최신 한 장을 쓴다. 요청 간격은 최소 90 ms이고 한 주기를 놓치면 기준 시각을 다시 잡는다.
- 새 원본이 한 장이면 현재 수신 후 90 ms와 직전 채점 원본 수신 후 130 ms 중 **늦은 시각**까지 두 번째 장을 기다린다. 다만 다음 예정 시각에서 80 ms 뒤와 직전 요청에서 150 ms 뒤 중 이른 시각이 대기 상한이다. 새 원본이 오면 다시 선택한다. 수신 시각을 기준으로 삼아 직전 원본이 요청을 기다린 시간이 다음 대기에 누적되지 않게 한다. 저속으로 전환할 때도 다음 장이 먼저 오면 첫 장을 건너뛸 수 있다.
- 최근 10개 수신 간격 기준 15 Hz 미만이거나 85 ms 이상 간격이 두 번 연속 발생하면 두 번째 장 대기를 해제한다. 18 Hz 이상으로 복귀하면 다시 적용한다. 300 ms 넘게 입력이 없으면 카메라 중단을 표시하고 재수신 때 주기를 새로 측정한다. `/state`에서 `recent_camera_hz`, `input_warning`, `camera_resumes`를 확인한다. D 키 전환 중에는 새 모드의 첫 영상이 준비될 때까지 기존 화면을 유지한다.
- 카메라가 20 Hz보다 계속 느리거나 도착 간격이 불규칙하면 `--cadence timer`로 비교할 수 있다. 이 방식은 100 ms마다 당시 최신 원본을 택한다. 두 방식 모두 새 영상만 채점한다. 선택한 방식은 `/state`, `observer_configuration.json`, `rates.json`의 `cadence`에 남는다.
- 카메라 원본을 5초간 RAM에 보관한다. 64 MiB에 먼저 도달하면 오래된 영상부터 제거하고 `ring_byte_evictions`에 센다. 인지·GP·자동 검수와 화면 목표는 각각 10 Hz다. 150 ms를 넘긴 입력은 새로 채점하지 않는다. 새 결과마다 한 번만 판정한다.
[화면 서버](b2_web.py)에서 `/session`으로 [경고 표시](session.js)에 상태를 전달한다. 진단용 최근 4,096건의 `p95_ms`는 `/state`를 요청하거나 종료할 때 계산한다.

| 항목 | 시각 기준과 의미 |
|---|---|
| `input_ttl_seconds` 0.150 | 채점 **요청 전**의 원본 나이 상한. 초과분은 `expired_inputs`에 기록한다. |
| `source_age_seconds`, `score_delayed` | **마지막으로 수락한 점수**의 원본 나이가 250 ms를 넘으면 `SCORE DELAY`를 표시한다. 첫 점수 전에는 나이가 비어 있다. 새 결과를 받으면 다시 판정한다. 수신 또는 동기화된 카메라 시각부터 재며 브라우저가 멈춘 시간은 별도로 검증해야 한다. |
| `input_warning` | 원본 수신 저하 또는 300 ms 초과 중단을 알린다. 화면 연결 자체가 끊기면 마지막 영상을 숨긴다. |
| `recording_blocked_reason` | 저장이 막히면 `RECORDING STOPPED`와 사유를 표시한다. `low_disk`는 디스크 여유, `event_byte_limit`는 세션 용량, `writer_queue_limit`는 쓰기 대기열 한도다. 이후 점수가 계속 갱신돼도 새 클립 저장 여부를 확인해야 한다. |

### 클립 저장과 사후 검수

- B2 점수 0.7305 이상 2회에 진입하고 0.65745 미만 3회에 해제한다. GT Audit은 기본 꺼짐이며 `--audit`으로 켠다. 앞 5초와 뒤 최대 10초를 포함해 클립당 최대 30초다. 오류가 지속되면 다음 클립으로 이어진다. 세션의 원본은 최대 2 GiB이며 디스크 여유 20 GiB를 남긴다.
- [기록기](../../../src/quality_estimation/scored_recording.py)는 클립 내 채점 원본 전부와 진입 점수 이상인 각 원본 수신 시각의 전후 250 ms에 들어온 JPEG를 보관한다. 한 클립 안에서는 원본별 한 장만 쓴다. 후행 경계에 늦게 도착한 판정 때문에 종료 시각부터 약 2.25초 동안 추가 판정을 반영한 뒤 목록을 확정한다. 디스크가 밀리면 쓰기 시간도 더 걸린다. 대기 중에는 디스크에 RGB를 쓰지 않는다.
- [쓰기 대기열](../../../src/quality_estimation/queued_recording.py)은 JPEG 64 MiB와 전체 작업 512개를 상한으로 둔다. 그중 8개는 선택 기록·마감용이다. 5초 RAM 버퍼와 별도다. 원본과 선택 기록을 순서대로 쓴 뒤 검수 대상 확인을 요청한다. 대기열이나 용량이 부족하면 화면의 저장 중단 경고와 `recording_blocked_reason`에서 확인한다. `--sync-writes`로 동기 쓰기와 비교할 수 있다.
- 종료할 때 구독 해제, 진행 중인 저장, 검수 확인, 클립 확정을 마칠 때까지 기다린다. `rates.json`에서 `writer_pending_jobs`, `writer_pending_bytes`, `acquisition_commits_pending`, `failed_acquisition_commits`가 0이고 `writer_error`와 `recording_blocked_reason`이 비어 있는지 확인한다. 동기 쓰기에서는 대기열 항목이 생기지 않는다.
- Ctrl+C 또는 `--seconds 120` 등으로 종료하면 세션의 `rates.json`과 `archive/events/review.html`을 확인한다. 5 Hz는 채점 원본의 매 두 번째 장, 10 Hz는 채점 원본 전부, 저장 전체는 미채점 보강분까지 보여 준다. 실제 간격은 수신 상태에 따라 달라진다. HTML을 옮길 때는 클립 폴더도 함께 옮긴다. 세션 경로를 인자로 `python3 -B scripts/experiments/b2_drive/b2_review_page.py`를 실행하면 확정된 클립으로 페이지를 다시 만들 수 있다.

ROS 없이 확인하려면 같은 명령에 `--replay "$JPEG_DIR"`를 추가한다. 폴더 안의 JPEG를 파일명 순으로 20 Hz에 맞춰 읽고 `CONTROLLED_FIXTURE.json`을 남긴다. 재생 시각으로 실주행의 카메라 지연이나 IoU 정확도를 판단할 수 없다.

### ROS 재연결과 중단된 세션 검수

[구독기](ros_camera.py)는 연결된 발행기가 없을 때 초당 한 번 ROS master에 현재 노드의 토픽 등록을 확인한다. master가 응답하고 해당 등록이 사라졌을 때만 다시 구독한다. 구독기와 네트워크가 유지된 상태에서 master 프로세스가 다시 시작되는 경우에 적용된다. [화면](session.js)은 관찰기 연결이 끊기면 마지막 영상을 숨기고 재연결을 시도한다. 카메라 입력 지연은 기존 HUD의 별도 경고로 확인한다.

중단된 세션은 [검수 복구 도구](recover_review.py)로 새 폴더에 복사할 수 있다. 녹화를 마친 원본 세션을 첫 번째 인수로, 원본 밖에 새로 만들 폴더를 두 번째 인수로 지정한다. 복사할 용량을 먼저 확인한다.

```bash
python3 scripts/experiments/b2_drive/recover_review.py "$B2_SESSION" "$B2_REVIEW_COPY"
```

`clip.json`과 `frames.jsonl`의 장수·바이트 합계, 판정 원본과 모든 JPEG의 SHA-256을 대조한다. 새 폴더의 `recovery.json`에서 복사·제외 결과를, `archive/events/review.html`에서 검증된 클립을 확인한다. 원본과 미완료 클립은 그대로 둔다. 복사본은 사후 검수에만 쓰며 GP 수집 확인이나 학습 등록을 복원하지 않는다.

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
