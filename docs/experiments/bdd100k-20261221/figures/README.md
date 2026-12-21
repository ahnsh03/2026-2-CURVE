# BDD100K 실도로 발표 사진

[검증 결과](../README.md) · [원본 JPEG 12장](rgb/) · [발표용 비교 그림 6개](pairs/) · [사진 이용 조건](LICENSE-BDD100K.txt)

사진을 누르면 1280×720 원본이 열린다. 각 행의 **비교 그림**은 원본, 공개 TwinLiteNet+ Medium의 예측(청록), 저자 배포 정답(금색)을 나란히 보여준다. 발표에 바로 쓸 수 있는 2560×1440 PNG다.

| 장면 | GP 미선별 | GP 검수 대상 |
|---|---|---|
| **주간 도로**<br>[비교 그림](pairs/01_daylight.png) | [![주간 도로 01](rgb/01_daylight.jpg)](rgb/01_daylight.jpg)<br>01 · 실측 IoU 40.24% | [![주간 도로 02](rgb/02_daylight.jpg)](rgb/02_daylight.jpg)<br>02 · 실측 IoU 14.52% |
| **빗길**<br>[비교 그림](pairs/02_rain.png) | [![빗길 03](rgb/03_rain.jpg)](rgb/03_rain.jpg)<br>03 · 실측 IoU 40.36% | [![빗길 04](rgb/04_rain.jpg)](rgb/04_rain.jpg)<br>04 · 실측 IoU 18.31% |
| **도심**<br>[비교 그림](pairs/03_city.png) | [![도심 05](rgb/05_city.jpg)](rgb/05_city.jpg)<br>05 · 실측 IoU 50.24% | [![도심 06](rgb/06_city.jpg)](rgb/06_city.jpg)<br>06 · 실측 IoU 13.57% |
| **도로변 적설**<br>[비교 그림](pairs/04_winter.png) | [![도로변 적설 07](rgb/07_winter.jpg)](rgb/07_winter.jpg)<br>07 · 실측 IoU 49.75% | [![도로변 적설 08](rgb/08_winter.jpg)](rgb/08_winter.jpg)<br>08 · 실측 IoU 14.47% |
| **야간**<br>[비교 그림](pairs/05_night.png) | [![야간 09](rgb/09_night.jpg)](rgb/09_night.jpg)<br>09 · 실측 IoU 40.60% | [![야간 10](rgb/10_night.jpg)](rgb/10_night.jpg)<br>10 · 실측 IoU 17.88% |
| **이중선과 터널**<br>[비교 그림](pairs/06_double.png) | [![이중선과 터널 11](rgb/11_double.jpg)](rgb/11_double.jpg)<br>11 · 실측 IoU 37.51% | [![이중선과 터널 12](rgb/12_double.jpg)](rgb/12_double.jpg)<br>12 · 실측 IoU 0.58% |

7열 검수 GP가 검증 사진 10,000장 중 상위 2,000장을 먼저 골랐다(시드 42). IoU는 정답과 대조해 사후 계산했다. 위 사진은 차선이 잘 보이는 장면을 평가 후 직접 골라 묶은 사례다. 전체 성능은 [검증 결과표](../README.md)를 사용한다.

터널 사진 12는 예측한 선과 정답의 위치가 어긋나 겹치는 픽셀이 적다. 모델이 차선을 전혀 출력하지 않은 경우와 구분한다.

## 출처와 이용 조건

- 사진은 F. Yu et al., [BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst), CVPR 2020의 검증 자료에서 발췌했다.
- 예측과 이진 정답은 [TwinLiteNet+](https://github.com/chequanghuy/TwinLiteNetPlus)의 공개 Medium 가중치와 저자 배포 마스크를 사용했다. CURVE 팀이 [비교 그림](../../../../scripts/experiments/bdd100k_curve/visible_lanes.py)을 제작했다.
- 교육·연구용 자료다. 재배포 시 [BDD100K 저작권 및 이용 조건 전문](LICENSE-BDD100K.txt)을 함께 보존한다. [공식 고지](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)
