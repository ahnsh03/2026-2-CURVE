# CURVE 기술 문서

CURVE는 전방 영상에서 차선 검출 오류가 예상되는 장면을 선별한다. 주행 중에는 검수용 클립을 기록한다. 정답 연결과 재학습은 오프라인에서 수행하고, 별도 도로에서 성능을 평가한다.

[프로젝트 페이지](https://ahnsh03.github.io/2026-2-CURVE/) · [실험 기록](experiments/README.md) · [모델명과 원장 ID](experiments/study-index/README.md) · [모델과 가중치](../models/README.md)

## 현재 온라인 구성

[실행 명세](../models/online/current.json)의 `gp-cumulative-joint22-20261220`은 **B-ASMC / 20K-NEW / CUM / GP-R3** 인지모델과 **1,912장으로 적합한 22열 GP**를 사용한다. 검수 정책과 가중치는 이 명세에서 함께 확인한다. 주행 중 수집한 장면의 학습 편입은 별도 검토를 거친다.

온라인과 오프라인은 [22열 특징과 표본 보강 방식](guides/ROI와_특징추출.md)을 공유한다. 온라인은 [환경 군집별 기준](guides/환경군집과_검수정책.md)을 적용한다. 논문에서 비교한 15K-NEW는 별도 모델 계보다. [실험별 식별자와 평가 조건](experiments/study-index/README.md)에서 같은 회차 이름을 쓰는 모델을 구분한다.

## 작업별 가이드

| 목적 | 시작점 |
|---|---|
| 설치와 주행 녹화 | [개발 환경](guides/개발환경.md) · [MORAI 설정과 ROS 실행](guides/온라인_녹화_실행.md) |
| 학습 데이터 구성 | [원본 등록과 정답 연결](guides/데이터_등록과_특징정답.md) · [9영역 특징 추출](guides/ROI와_특징추출.md) |
| 품질 추정과 장면 선택 | [GP와 불확실성](guides/품질모델_학습과_불확실성.md) · [환경 군집과 검수 정책](guides/환경군집과_검수정책.md) |
| 재학습과 평가 | [모델 갱신 판단](guides/인지모델_재학습과_갱신판정.md) · [독립·누적 실험](project-page/independent-study.md) · [가중치와 재현](experiments/controlled-202612/README.md) |
| 규약과 비교 근거 | [입출력 규약](contracts/) · [기존 실험 근거](baselines/) · [참고 논문](baselines/참고논문_베이스라인.md) |
| 산업체 활용 방안 | [차선 인지에서 출발한 적용 도메인 비교](guides/industry-applications.md) · ADAS 차선 검수, 노면 기호 점검, PCB 재검사 등 8개 업무 |
| 프로젝트 페이지와 발표 | [페이지 편집과 근거](project-page/README.md) · [발표 자료](presentations/) · [흐린 새벽 검출 사례](presentations/poster/cloudy-dawn-30m/README.md) |

## 문서 관리

새 결과는 [실험 목차](experiments/README.md)에 연결한다. 실행 방법이 바뀌면 가이드와 위 배포 구성을 함께 확인한다. [이전 설계와 가이드](archive/README.md)는 작성 당시의 기준을 보존한다.

저장소 루트에서 `python3 scripts/check_docs.py`로 Git 관리 문서의 목차, 파일 경로와 보존 해시를 점검한다. 새 문서는 Git 인덱스에 추가한 뒤 다시 확인한다. 원본 영상, 전체 학습 원장, 개인 경로는 공개 문서에서 제외한다.
