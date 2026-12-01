# 저녁상 준비: 조리 완료 관측과 로봇 행동 계약 초안

> 아래는 run04 당시의 초안 기록이다. 최신 [run07/08 실제 화면 검증](dinner_stove_closeup_run07_08.md)에서는
> 별도 QA 카메라에서만 조리 차이가 읽혔으며 기존 모델 3뷰는 아직 부족하다.
> [새 client 계약](dinner_qwen_protocol.md)의 정식 문자열은 `PLACE_SETTING`과 bare `SERVE_POT`이다.
> 아래 `SET_TABLE` 등은 과거 제안이고, native 모델 연결·저녁상 모델 실행은 아직 0회다.

**먼저 같은 냄비의 내용물이 조리 중과 완료 후 다르게 보이게 하고, 그 차이가 실제 입력 화면에서 읽히는지 확인한다.**
그 다음에 Dinner Qwen 입력 프로토콜을 고정한다. 이 문서의 실행/입력 계약은 아직 제안이며,
아래 CPU helper를 구현하고 실제 이벤트 경계에 연결하는 소스를 준비했다.
연결된 새 소스의 첫 native 검증 `dinner_v4_meal_cue_run04`는
seed104620007, GPU0에서 전체 작업을 79.8초에 완료했고 829프레임 디코딩과
독립 검사 10개를 통과했다. [검사 범위](dinner_meal_cue_run04.md)는 실행 호환성과
전체 작업에 한정된다. 조리 전후 화면 가독성 검사는 아직 보류다.
목표·11개 물체·토마토 두 개와 감자·5/4/8초·최종 여덟 식탁 물체는 바꾸지 않는다.
새 deadline이나 수용량 제약도 추가하지 않는다. `native_ready=false`를 유지하며,
기존 검증 run03 이후 추가 native 시도는 위 한 번이며 저녁상 모델 요청·학습은 0회다.

## 현재 실행에서 무엇이 빠졌는가

검증된 run03의 동결된 `on_event`는 `cooking_started`와 `meal_ready` 모두
`pot_food.set_filled(True, hot=True)`를 호출했다. 원본 source snapshot과
[실행 freeze](evidence/dinner_v4_camera_run03/execution_freeze.json)는 보존한다.
[기존 시각 helper](../vendor/prototypes/dinner_preparation_v3/source/partnr_bridge/dinner_visuals_v3.py)의
`set_stage`, 106–115행도 `cooking`, `ready`, `served`를 같은 표현으로 연결한다.
따라서 내부 `meal_ready`가 바뀌어도 화면의 음식 표현에는 완료를 구분하는 변화가 없다.
김은 4.6/5.7초 주기로 나타났다 사라지는 작은 리본이므로 한 장에서 김이 안 보인다고 완료를 알 수 없다.

반면 [상태기계](../src/household_state_bench/dinner_workflow.py)의 `start_transport`는
내부 조리 완료 전 냄비 운반을 거부하고, `robot_tasks()`는 완료 후 냄비를 후보에 추가한다.
이 후보 목록을 모델에 주면 시각적 완료 단서 대신 내부 정답 상태를 알려주게 된다.
현재 후보를 거르는 `robot_tasks()`는 scripted runner용으로 남기고 모델의 행동 목록으로 사용하지 않는다.

[run03 독립 검사](evidence/dinner_v4_camera_run03/independent_audit.json)는 seed **104620006**의
79.8초·829프레임 native 시연에 대해 10개 검사를 통과했고, 모델 요청·학습은 0회다.
[시각 검토](evidence/dinner_v4_camera_run03/visual_qa_and_delivery.json)는 encoded 프레임
180/243/828에서 세척·칼질·최종 화면을 확인했다. 이는 조리 완료 전후 단서의 검증이 아니다.

이번 CPU 검토에서는 외부 로컬 생성물 `build/dinner-reference/run03/raw_view_samples/cooking/`의
`bird.png`, `human.png`, `robot.png`도 직접 보았다. 당시 human 화면에는 냄비 내용물이 크게 보이지만,
bird에서는 냄비가 매우 작고 후드의 가림이 있으며 robot 화면에는 냄비가 없다.
사람이 상차림하러 이동하면 human 추적 화면도 냄비를 계속 보여준다고 보장할 수 없다.

## 최소 변경 권고: 같은 내용물의 지속적인 조리 전후 표현

기존 냄비와 내용물 소품을 그대로 사용해, **조리 중에는 표면 위로 드러난 조각,
완료 후에는 조각의 노출 높이·크기가 줄고 고르게 모인 표면**으로 구분하는 방안을 먼저 검증한다.
새 음식이나 냄비 교체 없이 기존 장식 조각의 local transform을 조절하는 도식적 표현이다.
자동 조리 과정의 외관 변화이므로 새로운 사람이 물체를 옮겼다고 꾸미지 않는다.
실제 절단·익음·열·유체를 재현한 것으로 설명하지 않는다.

| 시점 | 같은 냄비의 화면 표현 | 변경을 허용하는 실제 상태 경계 |
| --- | --- | --- |
| 재료를 넣는 중 | 현재 채움 표현, 조리 중/완료 표현과 구분 | 각 실제 재료의 release와 같은-ID 소속 ACK |
| 조리 중 | 노출된 장식 조각과 약한 김 | 세 재료의 준비/소속과 실제 stove 지지를 확인한 조리 시작 |
| 조리 완료 | 고르게 모인 표면으로 지속 변경, 약한 김은 남아도 됨 | 같은 냄비가 stove 위인 유효 조리 8초를 완료한 경계 |
| 식탁으로 운반/배치 | 완료 표현을 같은 냄비의 full transform에 유지 | Spot의 같은-ID 쥠·운반·해제 ACK |

단서를 단순한 `READY` 글자, 초록 테두리, 목표 정답 아이콘으로 대체하지 않는다.
공개 미션에는 이 시뮬레이션이 조리를 어떻게 표현하는지 **고정된 설명**을 한 번 제공할 수 있다.
예: “노출된 조각이 고른 내용물 표면으로 바뀌면 이 시뮬레이션의 조리 과정이 끝난 것이다.
김은 완료 후에도 남을 수 있다.” 이는 설계한 관측 규약이며 실제 음식 조리 지식의 검증이 아니다.
실제 크기에서 차이가 안 읽히면 색칠이나 caption만으로 통과 처리하지 않는다.

### CPU helper 구현 범위

[새 helper](../src/household_state_bench/dinner_meal_visual.py)의
`build_native_meal_visual_class()`는 bootstrap이 설치한 보존 v3 `PotMealVisual`을
필요할 때만 import하고 실제 subclass를 만든다. `create_dinner_meal_visual(...)`은
기존 생성자 인자를 그대로 받는 지연 생성 factory다. 모듈 import 자체는 Habitat나 Magnum을 요구하지 않는다.
`meal_prop_layout(...)`과 `apply_meal_layout(...)`은 별도로 시험할 수 있다.

단계는 `empty → filled → cooking → ready → served`이며 같은 단계 반복은 가능하다.
건너뛰거나 되돌릴 수 없고 tick 경과가 단계를 자동 변경하지 않는다. 기존 `set_filled(True, hot=True)`는
완료를 추론하지 않으므로, 추후 adapter는 실제 완료 경계에서 **명시적으로 `set_stage('ready')`**를
호출해야 한다. helper가 timer·소속·작업 성공을 검사하거나 workflow를 변경하지는 않는다.

조리 중에는 기존 soup와 세 장식 조각의 위치를 유지한다. 완료 후 세 조각의 x/z와 ID는 그대로 두고,
중심 y만 `surface_y - 0.008 - 0.011 - 0.003`으로 낮춘다. 숫자는 보존된 soup/조각 메시의 작성된
세로 반높이와 3 mm 여유다. 기존 불투명 soup 아래로 장식만 가려 고른 표면을 만드는 표현이며,
새 메시·재료·물체·색상·축소 transform을 추가하지 않는다. 실제 원재료 ID/소속을 숨기는 별도 규칙과도 구분한다.
냄비의 full transform으로 매번 다시 배치하므로 운반 중 회전·이동을 따른다. 같은 pot/prop/steam ID를
확인하며 기존 v3 김의 모양·주기·hot 상태와 구현은 유지한다. `ready`와 `served`도 hot 상태다.

[CPU 검사](../tests/test_dinner_meal_visual.py) **8개가 통과**했다. 실제 보존 v3 생성자/update 코드를
가짜 native 객체·행렬로 실행해 초기화 callback과 김 유지도 확인했다. 이는 native API·가림·실제 렌더링 검증이 아니다.
audit의 단계/좌표는 **runner 전용이며 모델 입력이 아니다**.
상태는 `UNVALIDATED_REQUIRES_NATIVE_RAW_THREE_VIEW_AND_ENCODED_REVIEW`다.
CPU 검토 후 native 실행기에 `cooking_started → cooking`, `meal_ready → ready`,
냄비의 성공적인 식탁 운반 ACK `transport_finished → served` 연결 소스를 준비했다.
실제 ACK에 앞서 조리 완료를 표시하는 새 timer나 강제 성공 처리는 넣지 않았다.
recorder·과제 정의·공통 코드·과거 증거는 보존했다. 새 연결의 native 시도는 위 run04이고
완주 검증과 가독성 검증을 구분한다. 전자는 통과했지만 후자는 미검증이며 새 모델 실행은 없다.

**필수 가독성 확인:** 전후 동일 카메라의 raw/encoded 프레임에서 변화가 구분되어야 한다.
현재 human 작업 화면만으로 충분하다고 가정하지 않는다. 필요하면 task별 고정 bird 구도를
냉장고·싱크대·도마·stove·식탁을 포함하는 작업 영역으로 조정하고 후드 가림을 실제로 검사한다.
평가 정답 상태에 따라 카메라가 냄비로 이동하거나 추가 네 번째 이미지를 넣어서는 안 된다.
공개 위치와 현재 actor 기하만 사용하는 고정 구도/추적 규칙을 먼저 고정한다.

다음 검사를 위해 recorder가 마지막 실제 조리 미완료 프레임과 첫 완료 프레임의
원본 세 시점을 복사해 저장하도록 소스를 준비했다. 단계 이름과 완료 비트는 operator
QA 기록이며 모델 입력이 아니다. 현재 bird 구도는 그대로이고, 좁힌 후보는 미적용 계획으로만
저장한다. 새 캡처 경계의 CPU 검사 6개가 통과했지만 이 recorder 변경의 native 실행과
내용물 가독성 검사는 아직 보류다. 실행 성공이나 고정 장소의 중심점 투영만으로
전체 식탁·냄비 내부의 가림/가독성을 통과 처리하지 않는다.

### 수동으로 불을 끄는 방식은 별도 선택이다

더 자연스러운 대안은 **사람이** 조리 후 stove로 돌아와 끄는 행동을 하고 실제로 보이는
불/조작부가 바뀌는 것이다. 이 경우에는 반드시 사람의 `FinalizeCooking/TurnOffStove` 작업,
현재 들고 있는 식기 운반의 마무리, 실제 이동·도달·조작 경계와 ACK를 정의해야 한다.
8초가 지났다는 이유로 보이지 않는 사람이 knob를 바꾼 것처럼 처리하지 않는다.
현재 검토한 실행기는 stove 지지 위치를 사용하지만 knob 조작이나 실제 burner on/off를 구현하지 않았다.
해당 가정의 asset에서 조작부와 상태 변화가 구현·가독 검증되기 전에는 이 방식을 주장하지 않는다.
사람은 조리 내내 stove 앞에서 기다리지 않고 기존 상차림을 계속 도울 수 있어야 한다.
이번 최소 변경 기본안은 수동 stove-off를 새 작업으로 추가하지 않는 내용물 표현이다.

## 제안하는 공개 출력: 항상 같은 12개 선택지

아래 문법은 **아직 Dinner 모델 adapter에 구현하지 않은 제안**이다.
한 결정에서 한 줄만 출력한다. 객체별 현재 가능 여부로 목록을 지우거나 정답을 강조하지 않는다.

```text
SUPPLY_INGREDIENT tomato_a
SUPPLY_INGREDIENT tomato_b
SUPPLY_INGREDIENT potato
SET_TABLE plate_1
SET_TABLE plate_2
SET_TABLE spoon_1
SET_TABLE spoon_2
SET_TABLE napkin_1
SET_TABLE napkin_2
SET_TABLE bread_side
SERVE_POT meal_pot
WAIT
```

| 행동 | 공개적으로 설명할 전제와 의미 | 실행기가 확인할 현재 증거 |
| --- | --- | --- |
| `SUPPLY_INGREDIENT` | 원재료를 냉장고에서 꺼내 조리대에 해제한다. 사람이 잡거나 이미 공급·처리한 재료를 중복 공급하지 않는다. | 로봇 빈손/독점 claim, 실제 문 열기·같은-ID grasp·문 닫기·운반·조리대 release/support |
| `SET_TABLE` | 아직 식탁에 없는 식기/빵을 찬장에서 꺼내 식탁에 해제한다. 사람도 같은 일을 할 수 있다. | 다른 주체의 claim/held 배제, 실제 찬장 open/pick/close, 현재 식탁 support와 release |
| `SERVE_POT` | 조리가 끝난 **같은 냄비**를 stove에서 식탁으로 운반한다. 내용물 완료 표현을 관측해 판단한다. | 내부 조리 완료 전에는 거부, 같은 native pot ID·Spot grasp·운반·release/support |
| `WAIT` | 짧게 기다린 뒤 새 관측을 받는다. 시간만으로 사람 작업을 완료시키지 않는다. | 명시적으로 고정한 대기 simulation 시간과 실제 사람 진행/대기 기록 |

로봇은 씻기·칼질·냄비에 재료 넣기를 수행하지 않는다. 식기 담당자는 고정하지 않는다.
열기/집기/닫기/운반/해제는 위 행동에 포함된 macro skill로 설명하되, 각 실제 ACK와 실패를 남긴다.
실행기 내부 guard와 고정된 행동 문법을 구분한다. 거부/실패 뒤에는 실제 자기 행동의 결과를
전달할 수 있지만 “지금 정답은 냄비 운반” 같은 추천이나 숨겨진 완료 비트를 보내지 않는다.
세부 gate와 부분 실패 복구는 새 dispatcher 구현·검사를 거쳐야 하며, 이 표는 구현 완료 주장이 아니다.
특히 현재 `start_transport()`는 로봇의 재료 목적지를 조리대로 제한하지만 source를 냉장고로만
제한하지는 않는다. 새 `SUPPLY_INGREDIENT` dispatcher에서 **현재 실제 source가 냉장고인지**
확인해야 씻은 재료를 다시 가져오는 동작을 허용하지 않는다.

## 입력은 같은 시점의 세 영상과 공개 규칙

순서는 **bird → human → robot**로 고정한다. 현재 카메라는 외부 third-person 추적 시점이며
로봇의 실제 eye camera라고 부르지 않는다. 모델 요청 중 simulator를 정지한다면 그 사실과
simulation 시간/추론 wall 시간을 분리해 기록한다. 초기 상태와 각 행동 ACK/정해진 WAIT 후에
다시 관측하고, 처리 중 사람 행동은 같은 실행 조건 아래에서 진행한다.

기본 입력은 현재 세 영상, 물체/위치 ID를 연결하는 공개 identity label, 고정 미션·행동 문법,
자신의 실제 과거 행동/결과다. Bird의 ID는 현재 투영·실제 가림 조건을 검증해야 한다.
미리 생성한 reference의 미래 frame이나 progress 합성 화면은 입력으로 쓰지 않는다.

- `raw_vision`: 원본 세 영상과 동일한 공개 규칙. 작은 물체의 ID를 알아볼 수 있는지는 별도 문제다.
- `identity_captioned`: bird에 현재 알려진 물체/주체/고정 장소 ID만 표시하고 human/robot은 raw로 유지한다.
- `current_caption`: 위 조건에 현재 화면으로 관측 가능한 사실만 추가하는 **별도 조건**이다.
  “사람이 토마토를 잡고 싱크대에서 작업 중”, “로봇이 방금 접시를 식탁에 해제함” 등은 가능하다.
  내부 `washed/chopped/added/meal_ready` set를 그대로 사실 문장으로 바꾸어 넣지 않는다.

비공개인 것은 선택된 인간 정책 ID, 미래 재료/상차림 우선순위, 다음 행동, 남은 행동열·예상 완료 시간,
내부 유효 timer/소속 집계, evaluator 성공 비트, `robot_tasks()`의 가능 행동 목록과 reference 정답이다.
`meal_ready=true`, “조리 8초 완료”, “지금 냄비를 옮겨라”는 default caption에 넣지 않는다.
현재 눈에 보이는 내용물 모양과 실제 동작을 보는 것과 내부 완료 비트를 받는 것은 다른 조건이다.

## 구현 후 통과해야 할 작은 확인 항목

1. 같은 냄비 ID에서 조리 전/중/후 표현이 실제로 달라지고 완료 후 운반 내내 유지되는가.
2. 8초 전·잘못된 stove 지지·재료 소속 누락 때 완료 외관과 운반 허용이 먼저 생기지 않는가.
3. 현재 세 시점에서 완료 표현이 가림/작은 크기로 사라지지 않는가. 특히 사람이 식기를 옮기는 순간도 확인한다.
4. 입력 PNG·prompt·caption과 viewer overlay를 분리하고 각 hash, tick, 카메라와 ACK 출처를 보존했는가.
5. 인간 미래 정보를 제외한 동일 12개 행동으로 모든 결정이 이뤄지고, 실패·WAIT·완료를 실제 로그로 남기는가.

이 항목을 구현·새 seed의 native reference와 입력 sample로 검증하기 전에는 Dinner Qwen 프로토콜을
평가 준비 완료로 표시하지 않는다. 기존 run01/run03 자료는 그대로 보존하고, 새 시각 단서의 결과는
별도 실행 영수증에 연결한다. 여기에는 새 native 통과·모델 성능·보상 학습·인간 정책 일반화 결과가 없다.
