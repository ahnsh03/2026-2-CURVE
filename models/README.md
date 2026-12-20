# 검증한 추론 모델과 실행 버전

[출발 모델과 실험명](../docs/experiments/study-index/README.md) · [가중치와 검수 결과의 이름 대응표](../docs/experiments/study-index/names.csv)

## 기본 온라인 모니터

기본 모니터는 **B-ASMC / 20K-NEW / CUM / GP-R3 인지모델과 보강 GP22**를 함께 사용한다. 화면과 녹화기가 같은 추론값을 받는다. 3회차 학습 영상을 고를 때는 2회차 인지모델에 맞춘 GP를 썼다. 온라인 GP는 3회차 인지모델의 출력으로 다시 적합했다. [실행 버전](online/current.json) · [보정과 검증](review/gp-cumulative-joint22-20261220/adoption.json) · [ROS 녹화 검증](review/gp-cumulative-joint22-20261220/ros_replay.json) · [실행 방법](../docs/guides/온라인_녹화_실행.md)

기존 1,400장에 실제 영상 512장을 더하고 별도 1,000장으로 보정했다. [실시간·일괄 재생 비교](review/gp-cumulative-joint22-20261220/runtime_replay.json)에서 같은 영상의 추정값과 검수 진입을 확인했다.

수동 운전 관찰기는 [컨테이너/카메라 준비](../docs/guides/온라인_녹화_실행.md) 뒤 다음 한 줄로 실행한다.

```bash
roslaunch ml_quality_monitor online.launch
```

추론 코드나 모델을 갱신했다면 진행 중인 관찰을 끝낸 뒤 `docker restart data-flywheel-inference`로 GPU 서비스만 다시 시작한다. ROS 브리지는 유지된다. 서비스에 로드한 추론 코드나 모델이 실행 명세 및 로컬 소스와 다르면 관찰기 시작을 차단한다.

## 논문·프로젝트 페이지의 30 m 가중치

프로젝트 페이지에서 배포하는 30 m 실험의 차선 인지모델은 **B0 / 15K-NEW / CUM / GP-R3**이다. 매 회차 새 후보 15,000장에서 GP로 3,000장씩 골라 세 회차에 걸쳐 재학습했다. [가중치 받기](perception/twinlite-medium-gp-r3-30m-20261209/checkpoint.pt) · [체크포인트 해시와 학습 조건](perception/twinlite-medium-gp-r3-30m-20261209/release.json)

12월 8일 통제 실험의 B-ASMC, 독립 재학습 12건과 중간본, 도로 분할별 OLS·RF·GP는 [실험 가중치 안내](../docs/experiments/controlled-202612/README.md)에서 받는다.

## 12월 21일 B2 시연용 베이스라인

[B2-5C](perception/b2-5c-30m-20261221/checkpoint.pt)와 [B2-GP22](review/b2-gp22-30m-20261221/primary/joint_gp.npz)는 연구·시연용 한 쌍이다. 30 m 차선 IoU와 영역별 오류를 추정하며 5클래스 마스크를 출력한다. [가중치 식별표](../config/b2_models.json) · [검수 및 녹화 정책](../scripts/experiments/b2_drive/candidate_policy.json) · [샘플 실행](../scripts/experiments/b2_drive/README.md) · [주행 검증과 한계](../docs/experiments/b2-review/drive.md)

## 이전 실행과 검증 이력

[과거 설정과 측정 기록](online/history/README.md)에서 28열 GP, 12월 2일 r4와 11월의 녹화 정책을 확인한다. [개발 모델 조회](../src/quality_estimation/active_perception.py)와 [온라인 실행 설정](online/current.json)은 용도가 다르다.
