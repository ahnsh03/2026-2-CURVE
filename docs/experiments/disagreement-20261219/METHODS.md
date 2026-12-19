# 계산과 재현 근거

[실험 결과와 실행 명령](README.md) · [실험 코드](../../../scripts/experiments/disagreement_20261219/)

## 어떤 모델을 읽었나

[15K-NEW / CUM 원장](../study-index/README.md)의 30 m 선별 실험에서 R1은 B0, R2는 기존 GP1, R3는 기존 GP2의 인지 출력으로 평가했다. B0는 40 m로 학습했고 각 부모의 **선별 표적과 평가**는 모두 30 m다. R2·R3 부모는 원래 28열 선별로 만들어진 과거 체크포인트다. GP3는 R3가 끝난 뒤 얻은 모델이어서 이 세 회차의 부모에 들어가지 않는다.

[체크포인트·GP·보정 해시 원장](../study-index/weights.csv)과 부모별 저장 파일을 읽어 대조했다. 아래는 SHA-256의 앞 12자리다. 전체 해시와 프로토콜·membership 해시, 실제 설정, 재현 오차는 [parent_audit.csv](results/parent_audit.csv)에 있다. 여기서 `sha256`은 GP 파일의 해시다.

|회차|부모|인지 checkpoint.pt|선별기 gp.npz|calibration.npz|
|---|---|---|---|---|
|R1|B0|848fe4ab9685|90a2687d963b|bd147168ff1c|
|R2|GP1|2508cea6c10f|638fce91dd49|55238052c528|
|R3|GP2|0afc64d8299d|acec88ee35d7|b24c76b808d7|

[배포 번들](../../../models/review/gp-cumulative-joint28-20261208/primary/bundle_manifest.json)의 28열 순서와 [정책](../../../models/review/gp-cumulative-joint28-20261208/primary/policy.json)도 대조했다. 배포용 `joint_gp.npz`의 첫 표적명은 `whole_frame_lane_iou`이고 15K 부모들은 `lane_iou_30m`다. 세 부모의 실제 저장 GP와 배포 GP 모두 등방성, 길이 배수 4, 잡음 분산 0.02, 과제 상관 계수 0.5, 28개 열 가중치 1이다. [클래스](../../../src/quality_estimation/spatial_gp.py) 기본값 중 배수 2.8과 잡음 0.05는 이번 비교에 사용되지 않았다. [JointReview](../../../src/quality_estimation/joint_review.py)의 번들·표적·입력 수 검증은 유지했다.

## 28열 순서와 정의

[선택 특징 추출](../../../src/quality_estimation/selected_region_features.py), [영역 통계](../../../src/quality_estimation/region_candidates.py), [RGB와 출력 축소](../../../src/quality_estimation/roi10.py), [9영역과 전체 엔트로피](../../../src/quality_estimation/spatial_features.py)를 기준으로 한다. 마스크는 [roi9-front-v1](../../../config/roi9_front_v1/profile.json)의 원본 영역 ID를 최근접으로 320×180에 맞춘 것이다. 전역은 57,600칸, 근거리는 7,714+7,695=15,409칸, 원거리는 3,858+3,851=7,709칸이다. 좌우를 합친 통계는 각 칸을 한 번씩 센다.

신규 전방 RGB는 원 실험의 JPEG 품질 90 왕복을 거친다. RGB 통계는 1280×720에서 OpenCV INTER_AREA로 축소한 320×180 영상에서 구한다. R,G,B와 회색조 g는 8비트다. I=g/255, E는 g에 Canny(100,200,L2gradient=True)를 적용한 이진 에지다. ⟨·⟩는 해당 행의 ROI 내 평균이다.

모델 출력은 상하 12행씩을 잘라 640×360으로 맞춘다. 노면 표시의 4종 softmax를 p로 쓴다. 주행가능 argmax=1, argmax(p)∈{1,2}인 흰색·황색 차선, p₁+p₂, 정규화 엔트로피의 네 평면을 각각 float32로 2×2 평균하고 [0,1]로 자른다. 255를 곱해 rint로 반올림한 uint8을 float32로 255로 나눈 값이 차례대로 V, L, P, H다. 엔트로피는 −Σ pᵢ log(max(pᵢ,10⁻³⁵))/log(4)다. W(X)=Σ(LX)/ΣL이며 두 합은 float64 누적, 차선 질량 0이면 결과 0이다. Δ는 근거리 통계에서 원거리 통계를 뺀다.

|번호|저장된 이름|계산|
|---:|---|---|
|1|near_left.chroma|⟨(max(R,G,B)−min(R,G,B))/255⟩|
|2|near_left.blue_minus_red|⟨(B−R)/255⟩|
|3|near_left.edge_density|⟨E⟩|
|4|near_right.median_residual|⟨abs(g−medianBlur₃(g))/255⟩|
|5|hood.intensity|⟨I⟩|
|6|hood.dark_channel|median(erode₂ₓ₂(min(R,G,B))/255)|
|7|hood.dark_fraction|⟨1[g<40]⟩|
|8|hood.intensity_median|Q₅₀(g)/255|
|9|hood.blue_minus_red|⟨(B−R)/255⟩|
|10|hood.edge_density|⟨E⟩|
|11|near_left.drivable_fraction|⟨V⟩|
|12|near_left.lane_fraction|⟨L⟩|
|13|near_left.lane_probability|⟨P⟩|
|14|near_left.lane_weighted_entropy|W(H)|
|15|near_left.lane_weighted_probability|W(P)|
|16|near_right.drivable_fraction|⟨V⟩|
|17|near_right.lane_fraction|⟨L⟩|
|18|near_right.lane_probability|⟨P⟩|
|19|near_right.lane_weighted_entropy|W(H)|
|20|near_right.lane_weighted_probability|W(P)|
|21|global.lane_fraction|⟨L⟩|
|22|global.lane_probability|⟨P⟩|
|23|global.lane_weighted_entropy|W(H)|
|24|global.lane_weighted_probability|W(P)|
|25|global.top_entropy|축소·양자화 전 640×360에서 정규화 엔트로피 상위 23,040칸 평균. log 하한은 float32 tiny|
|26|near_minus_far.lane_fraction|Δ⟨L⟩|
|27|near_minus_far.lane_probability|Δ⟨P⟩|
|28|near_minus_far.lane_drivable_disagreement|Δ⟨L(1−V)⟩ = N−F|

N과 F는 각각 근거리와 원거리 전체 칸으로 나누며 14·15열 등의 차선 질량 분모와 구별한다. M=(N+F)/2, D=N−F도 float32 연산을 거친다. 실험은 기존 x의 공통 열과 순서를 그대로 쓰고, 제외 열을 물리적으로 삭제한 뒤 필요할 때만 끝에 두 열을 붙인다.

보관 예측에는 x, 환경 특징, 압축 차선 마스크가 있으나 V가 없다. [재추출기](../../../scripts/experiments/disagreement_20261219/extract.py)는 원래 RGB 입력 캐시와 각 부모의 `weights="model"`을 사용해 8장 단위로 재추론한다. 이진 두 평면의 2×2 평균은 0, ¼, ½, ¾, 1만 가능해 GPU 평균과 반올림을 적용해도 0, 64, 128, 191, 255가 된다. 각 부모·분할 첫 장을 실제 `reduce_heads`와 비교하고, 모든 행의 좌우 ⟨V⟩ 및 N−F를 11·16·28열과 정확히 대조했다. B0는 원래 학습 루프 진입 전의 cuDNN 설정, GP1·GP2는 학습 루프 이후의 deterministic=True, TF32 비활성 설정을 재현했다. CUDA 행렬곱 TF32는 모두 비활성이다.

## 적합과 선별

1. `membership.json`에 기록된 원래 순서와 예비 표본 교체를 고정한다. 회차마다 적합 풀 2,432장과 보정 풀 2,048장 중 각각 1,400장과 1,000장만 사용한다. 두 분할과 회차 후보의 ID 중복을 검사한다. 저장된 X 표준화 행렬·표적 평균과 대조한다.
2. [SpatialQualityGP.fit](../../../src/quality_estimation/spatial_gp.py)은 float64 적합 X에서 분산이 0인 열을 제거하고 남은 열별로 적합 평균을 빼고 표준편차(ddof=0)로 나눈 뒤 가중치를 곱한다. 세 부모는 `kernel_mode=isotropic`, `feature_groups=None`, `kernel_group_weights=None`, `x_weight_=1`이다. 이번 모든 구성에서 제거된 상수 열은 0개다. 보정과 후보는 이 적합 통계만 쓴다.
3. 표적 순서는 30 m 전역 차선 IoU, 근거리 FN 또는 FP, 원거리 FN 또는 FP, 상부·보닛 합산 FP이다. 출력별 평균과 표준편차로 표준화하고 0인 표준편차는 1로 둔다. 표준화 표적 Z에서 대각을 1로 맞춘 C=ZᵀZ/n을 만들고 과제 공분산 B=0.5I+0.5C를 사용한다. 모든 과제 쌍의 상관을 0.5로 고정하는 방식과 다르다. 정확 GP의 입력 공분산은 Matérn 3/2, k=(1+r)exp(−r), r=√3‖z−z′‖/ℓ이다. 잡음 분산은 표준화 공간에서 0.02다.
4. `auto`는 ℓ=4√p로 활성 열 수 p=25/26/27/28/29에 따라 20.000/20.396/20.785/21.166/21.541이 된다. 차원이 늘면 같은 거리에서 공분산이 커지며 추가 좌표는 거리도 바꾼다. `fixed`는 부모의 ℓ=4√28을 유지하도록 배수만 ℓ/√p로 바꿔 다시 적합한다.
5. 각 GP로 보정 1,000장을 재예측한다. 뒤 세 출력의 **자르기 전 평균**에 (1, 0.25, 0.5)를 곱해 더한 값을 S로 두고 보정 S를 정렬한다. 점수는 (S보다 작은 개수 + S 이하 개수)/(2×1,000)다. IoU 평균 μ만 [0,1]로 자른다. 보정 구간용으로 (실제 IoU−μ)/√max(잠재분산+0.02×표적분산,10⁻⁹)의 5·95분위도 다시 구한다. 선별 점수에는 불확실성 항을 더하지 않는다.
6. RGB 12열에서 만든 photometric8의 기존 5개 중심·표준화·거리 한계는 보관된 `refitted_photometric8_k5_s301202`과 배포 환경 파일 간 최대 차이가 모두 0이다. [환경 코드](../../../src/quality_estimation/compact_environment.py)로 재계산해 보관 후보별 group과 대조했다. C0·C1은 0.50, C2·C3·C4는 0.70, OOD는 0.60이다. μ가 기준보다 **작은** 후보부터 보정 백분위 내림차순, 동점은 ID 오름차순이다. 부족분은 μ−기준 오름차순, 동점은 ID 오름차순으로 채운다. 실제 모든 목록에서 통과한 후보가 3,000장을 넘었다.
7. 기존 네 구성을 먼저 선별해 원래 28열의 후보별 점수와 순서를 대조한다. 새 네 구성과 길이 고정 8개를 선별한 뒤 총 48개 목록의 ID와 해시, 특징 파일과 적합 분위수를 검사한다. 이후 후보 GT를 읽고 기존 12건의 분모·발견 수·중복 수·MAE와 부모별 오류 유형을 검증한다. [기존 재현 표](../drivable-features-20261218/review_replay.csv)와 일치해야 새 결과를 내보낸다. 후보에 접근하기 전 적합·보정의 GT만 사용한다.

## 판정과 집계

원래 캐시의 30 m 유효 영역(전방 깊이 코드 1~76과 교정 유효 마스크의 교집합)에서 흰색과 황색 차선을 합친다. 전체 IoU는 **허용 오차 없는** TP/(TP+FP+FN)이다. 합집합이 빈 811장은 IoU 관련 통계에서만 제외한다. 14,725 / 14,725 / 14,739장의 실제 IoU와 잘라낸 μ로 MAE, RMSE, 동순위 평균 Spearman을 계산한다. 합산은 44,189장을 이어 붙여 다시 계산한다.

공간 오류는 640×360에서 [가로·세로 각 1칸 허용 매칭](../../../src/quality_estimation/tolerant_review.py)을 사용한다. 근·원거리 FN은 가시성 처리된 GT가 200칸 이상이고 그중 매칭 비율이 0.8 미만일 때다. 근·원거리 FP는 예측 50칸 이상, 상부 네 영역과 보닛 합산 FP는 100칸 이상에서 예측의 GT 매칭 비율이 0.8 미만일 때다. FP 매칭에는 원래 유효 GT를 사용한다. 원 코드의 적합·보정 유효 조건도 검사한다. 각 근·원거리에서 원 GT 50칸 미만, 가시 GT 200칸 이상, 확정 FP 중 하나가 필요하며 상부·보닛 예측 50~99칸의 저정밀 사례는 제외한다.

후보 전체에서는 이 적합용 유효 조건으로 표본을 버리지 않는다. **주요 오류**는 근거리 FN·근거리 FP·상부와 보닛 FP의 합집합이며 원거리 단독 오류는 제외한다. 중복 사건은 한 프레임으로 센다. Precision=발견/검수량, Recall=발견/실제 주요 오류 수, 오류별 회수율=발견한 해당 오류/해당 오류 전체, 겹침률=기존 28열과의 교집합/검수량이다. 전체는 분자와 분모를 각각 합산한다. CSV 비율은 0~1이고 분모 0 또는 상수 입력으로 계산할 수 없는 값은 빈칸이다.
