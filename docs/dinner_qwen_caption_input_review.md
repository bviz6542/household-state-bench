# 과거 Qwen27B 입력의 자막 확인

발표용 영상에 있는 큰 제목·행동 설명·진행도 패널은 확인한 과거 Qwen 입력에 들어가지 않았다. **다만 물체 ID와 장소 ID 라벨은 모델용 bird 이미지에도 있었고, 밀집된 구역에서는 실제 물체를 가리거나 서로 구분하기 어렵다.** 따라서 영상 패널의 겹침과 모델 입력의 작은 라벨 혼잡을 구분해야 한다.

이 검토는 가족 여행 `family_qwen27b_pilot_v4`와 저녁상 `dinner_qwen27b_native_crop_v3_pilot_v1`의 저장된 실제 입력을 대상으로 한다. 새 Dinner v7/v8 영상은 해당 과거 실험의 입력 증거가 아니다. 새 모델 호출·학습·GPU 실행은 하지 않았다.

| 실제 사례 | 확인한 파일 | 관찰 |
|---|---|---|
| 가족 baseline episode1, decision0 | `build/family-reference/qwen-v4-episode1/episode_1_private_priority_01/decisions/0000/model_bird.png` | 1200×900 집 영상에 물체·장소 이름이 붙는다. 우측 주방의 작은 물품과 하단 세면용품 이름이 밀집한다. 발표용 상태 패널은 없다. |
| 가족 baseline episode1, decision63, WAIT | 같은 경로의 `decisions/0063/model_bird.png`, `human.png`, `robot.png`, `decision.json` | pack_station 주변에서 backpack·suitcase·toiletry_bag와 간식 라벨이 밀집해 물체/지지면 판독을 방해할 수 있다. human/robot 776×400에는 자막이 없다. `decision.json`은 이 세 파일을 실제 입력으로 기록한다. |
| 저녁상 native v3, decision51, WAIT | `build/dinner-reference/full-own-ack-probe-v1/original/case01/inference_request.json`, `model_bird.png`, `human.png`, `robot.png` | 실제 요청의 PNG URI 세 개를 디코딩하면 저장된 세 PNG와 각각 동일하다. bird 1200×800의 왼쪽 600×450 overview에는 ID 라벨이 조밀하고 일부 가림이 있다. 오른쪽 고정 냄비 확대에는 `stove`라는 패널 제목 외 상태 자막이 없고, 주황색 표면이 보인다. |
| 저녁상 native v3, decision63, WAIT | 위 경로의 `case02/inference_request.json`과 세 PNG | 동일하게 실제 URI 세 개와 저장 PNG가 일치한다. 왼쪽 ID 라벨은 여전히 혼잡하고 오른쪽 냄비 표면은 가려지지 않는다. human/robot은 자막 없는 raw 외부 카메라다. |

가족 decision63의 원래 전체 request는 이 로컬 영상 번들에 없어서 이번에 URI를 다시 디코딩하지 않았다. 대신 과거 resolver의 `build/family-reference/observation-probe-v1/resolved_metadata/resolved_manifest.json`에서 해당 원본을 `ELIGIBLE`로 판정한 기록과 실제 세 이미지가 일치함을 확인했다. `scripts/resolve_family_observation_probe.py`는 원래 request의 URI를 디코딩해 원래 선택 PNG와 바이트 단위로 같아야 통과한다. 로컬 `decision.json`의 실제 응답·입력 목록도 같은 세 파일을 가리킨다. 이 구분은 원본 request가 로컬에 없다는 한계를 숨기지 않기 위함이다.

코드에서도 경로가 분리된다. `family_qwen_policy.py`와 `dinner_qwen_policy.py`는 선택한 `model_bird.png`, `human.png`, `robot.png`를 각각 image URI로 보낸다. `family_visualization.py`의 `compose_frame`과 `dinner_visualization.py`의 recorder가 만드는 영상용 제목·진행도·행동 설명 패널은 이 PNG 목록을 대신하지 않는다. Dinner v3의 model_bird는 `dinner_composite_input.py`의 overview+stove 구성에 `dinner_native_crop_input.py`가 고정 crop을 적용한 명시적 입력이며, 발표 영상 전체 화면이 아니다. 실제 요청 텍스트는 공개 목표·역할·행동 목록과 이전 자기 행동 ACK이며 viewer progress 문구는 없다.

현재 결론은 **큰 발표 패널이 유입됐다는 증거는 없고, 모델용 ID 라벨의 가림은 실제로 있다**는 것이다. 이것만으로 WAIT의 원인을 확정할 수 없다. 가족의 current native state/public rules 진단에서도 대기가 남았고 Dinner에서 자기 행동 기록을 모두 제공한 두 진단도 WAIT였지만, 그 사실이 시각적 가림이나 다른 관측 문제를 배제하지는 않는다. 작은 라벨의 영향은 관측 표현만 바꾸는 별도 비교로 확인해야 하며, 현재 결과를 순수 추론 능력의 실패라고 단정하면 안 된다.
