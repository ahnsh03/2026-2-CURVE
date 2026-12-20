# 수동 주행용 온라인 관찰기

기본 실행은 [current.json](current.json) 한 곳을 기준으로 한다. B-ASMC / 20K-NEW / CUM / GP-R3 인지모델과 전체 화면 차선 IoU를 추정하는 GP22가 한 쌍이다. [12월 20일 고정본](gp-cumulative-joint22-20261220.json)은 이 조합을 재현하는 용도다. RTX 40과 50이 같은 설정을 읽는다.

[온라인 실행 안내](../../docs/guides/온라인_녹화_실행.md)에 따라 GPU 서비스와 ROS 컨테이너를 준비한 뒤 ROS 컨테이너 안에서 실행한다.

```bash
roslaunch ml_quality_monitor online.launch
```

이 런치는 차량을 제어하지 않는다. 실제 수신 RGB는 평상시 RAM 버퍼에만 두고 연속 검수 트리거에서 원본 JPEG 클립을 기록한다. HUD는 전체 차선 IoU 추정·GP 불확실성·기록 상태를 표시한다. 온라인 GT와 자동 학습 편입은 없다. `enable_gt_audit:=true`는 정상일 수도 있는 GT 탐색 표본을 별도 기록하는 실험 옵션이다.

[녹화 정책](../review/gp-cumulative-joint22-20261220/recording_policy.json)의 진입 기준은 검수 점수 0.6605 이상 2회 연속, 이탈 기준은 0.59445 미만 3회 연속이다. 이 값은 차선 IoU가 아니라 검수 점수에 적용한다.

## 목적별 다른 설정

- [B2 시연](../../scripts/experiments/b2_drive/README.md)은 5클래스 B2와 전용 30 m GP22를 사용한다. 기본 ROS 런치와 독립된 연구 경로다.
- [논문용 15K-NEW](../perception/twinlite-medium-gp-r3-30m-20261209/release.json)는 B0에서 출발한 별도 인지모델이다.
- [이전 세션 재생과 미채택 연구](history/README.md)에는 당시 모델·정책·화면을 구분해 두었다. 파일명에 있는 날짜나 R3·R4 번호로 기본 설정을 선택하지 않는다.
