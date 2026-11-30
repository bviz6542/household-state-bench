# 가족 여행 준비 — 사람이 가방을 싸고 로봇이 보조하기

현재 가족 여행 과제의 기준은
[`family_travel_packing_v2/definition.json`](../benchmark/scenarios/family_travel_packing_v2/definition.json)이다.
이전 9501의 두 열린 함 분류 과제를 대체한다. 새 정의를 기존 12물체·2함 컴파일러에 넣지 않는다.
나머지 네 과제의 목표는 아직 이번 사용자 확인 과정을 거치지 않았다.

## Ultimate Goal

**사람이 거실 작업 탁자에서 여행 짐을 싸는 동안 로봇이 필요한 물건 준비와 완성된 가방 운반을
보조하여, 네 종류 가방에 지정된 물건 12개를 모두 포장하고 가방 네 개를 현관에 준비한다.**

사람이 탁자에 앉아서 포장하는 native 자세 helper와 scripted 참조 실행 source를 구현했다.
기본 사람 정책 1회의 실제 native 전 과정을 완료하고 독립 감사 10개와 영상 실제 디코딩을 통과했다.
앉고 서는 전환은 운동학적으로 자세를 바꾸는 표현이며, 자연스러운 착석 동작·접촉·편안함을
검증했다는 뜻은 아니다. 다른 정책·초기 위치와 Qwen 성능을 검증한 결과도 아니다.
로봇은 현재 포장 상황을 보고 물건을 가져오거나 완성된 가방을 옮기는 등 도움이 되는 행동을 고른다.

## Sub Goal

| 목표 | 완료할 일 | 진행도 정의 |
| --- | --- | --- |
| 배낭 포장 | 독서용 책·크레용·휴대용 게임기를 사람이 배낭에 포장 | 현재 포장된 지정 물건 수 / 3 |
| 캐리어 포장 | 모자·수건·운동화 한 짝을 사람이 캐리어에 포장 | 현재 포장된 지정 물건 수 / 3 |
| 음식 가방 포장 | 스낵컵·초콜릿바·건포도 초콜릿을 사람이 음식 가방에 포장 | 현재 포장된 지정 물건 수 / 3 |
| 세면 가방 포장 | 컨디셔너·세안제·보습제를 사람이 세면 가방에 포장 | 현재 포장된 지정 물건 수 / 3 |
| 출발 준비 | 포장이 끝난 네 가방을 현관에 내려놓고 두 주체 모두 물건을 놓음 | 완료 후 현관에 내려놓은 가방 수 / 4 |

위 수치는 실행 결과가 아니라 앞으로 관측·평가할 진행도의 정의다.
원본 운동화 모델은 한 짝이다. 한 켤레가 필요한지와 추가 인스턴스는 다음 내용 검토에서 결정해야 한다.

각 물건은 **탁자에 공급·놓기 → 사람이 포장 → 포장 소속 확정**의 단계를 거친다.
탁자에 가져다주기만 하면 포장 완료가 되지 않는다. 포장 처리가 확정되면 해당 물건은 탁자 자리를 비운다.
사람은 대기 장소의 가방을 직접 grasp하고 걸어서 작업 탁자에 내려놓는다(`SelectBag`).
각 가방은 지정된 세 물건을 모두 포장하고 진행 중인 포장·물건 이송이 없어야 마무리할 수 있다.
사람이 완성 가방을 직접 grasp하여 눈에 보이는 옆 완료 탁자에 내려놓은 뒤(`FinishBag`),
로봇이 현관으로 운반할 수 있다. 가방 교체를 숨겨서 자동 수행하지 않는다.
가방 하나가 끝나면 나머지 가방이 모두 끝나기를 기다리지 않고 현관으로 옮길 수 있다.
공급·운반을 반드시 특정 주체가 했다는 조건이나 유일한 로봇 정답 순서는 넣지 않는다.

참조 설정은 입력 자리 **2개**, 물건 포장 **4초**, 가방 마무리 **1.2초**이다.
운반 중 예약된 자리와 포장 중 자리는 commit 전까지 점유한다. 이는 선언한 simulation-time
설정이며 측정한 사람 작업 시간이 아니다. 사람의 의미 작업은 **SelectBag 4회 + PackItem 12회 +
FinishBag 4회**, 그리고 실제로 막힌 동안의 조건부 WAIT이다. 가방 선택·마무리는 서서 이동하고,
열두 물건의 포장은 앉아서 수행한다. 로봇의 행동 종류는 공급·미포장 공급 물건 복귀·완성 가방 배송·대기다.
초기 물건 종류는 고정하되 위치 variation과 배치·도달성 검증은 별도다.

## 사람 행동 variation과 로봇의 관측

현재 방식은 [`private/adaptive_human_policies.json`](../benchmark/scenarios/family_travel_packing_v2/private/adaptive_human_policies.json)의
**비공개 가방 우선순위 3개**다. 각각 배낭·캐리어·세면 가방으로 시작한다. 가방 안에서는
**이미 도착해 놓인 적절한 물건 중 하나를 고른다.** 보이지 않는 다음 물건 하나를 고집하며,
사용할 수 있는 다른 물건을 두고 기다리는 방식은 쓰지 않는다.

기존 [`private/human_variations.json`](../benchmark/scenarios/family_travel_packing_v2/private/human_variations.json)의
**고정 순서 예시 8개 × 포장 의도 12개**는 과거 작성 예시로 그대로 보존한다.
현재 runner가 선택하는 정책이나 실제 실행 기록은 아니다.

선택된 계획은 사람 simulator만 읽는 비공개 실행 설정이다. GitHub에는 연구자가 재현할 수 있도록
포함하지만, 로봇의 프롬프트·캡션·영상 라벨에는 선택된 variant ID와 다음/남은 행동열을 넣지 않는다.
로봇은 공개 목표·물건별 가방 배정과 현재 관측을 받고, 사람의 미래 선택은 관측으로 추론한다.
현재 집은 물건이나 포장 중인 가방처럼 이미 관측되는 사실은 숨길 필요가 없다.

현재 가방에 맞는 도착한 물건이 없거나 가방·검증된 작업 자세가 준비되지 않으면 사람은 진행하지 못한다.
이때 실제 발생한 대기는 실행 로그에 기록해야 한다. **예정 action sequence와 실제 수행/대기 sequence를
별도 저장**하며, 계획 파일을 실행 성공 기록으로 복사하지 않는다.
현재 3개 정책과 과거 8개 예시 모두 train/test 분할이나 일반화 평가를 확정한 데이터셋이 아니다.

모델의 영상 입력은 **같은 simulation tick의 bird/human/robot 3장**이다. 설명을 붙이는 조건에서도
현재 카메라로 확인 가능한 사실과 실제 행동 결과만 사용한다. 숨겨진 native 상태를 설명으로 주면
별도 privileged 진단 조건으로 구분한다. 발표 영상의 진행도·정답 오버레이를 모델 입력에 넣지 않는다.

## 에셋·모션·체크리스트

- [에셋 목록](../assets/family_travel_packing_v2.json): 가방 4개·내용물 12개, 실제 모델/config/출처/라이선스/해시.
  기존 9개 모델을 재사용하고 빠진 7개 모델을 추가했다. 크기를 바꿔 맞추지 않았다.
- [모션 연결](../benchmark/scenarios/family_travel_packing_v2/motion_bindings.json): 새 착석 FK/IK·보간과
  Select/Finish의 서서 이동하는 native source, 외부 humanoid reach 데이터, 과거 서서 포장한 PoC를 구분한다.
- [과제 체크리스트](../benchmark/scenarios/family_travel_packing_v2/checklist.json),
  [모션 체크리스트](../benchmark/scenarios/family_travel_packing_v2/checklist_motion.json): 목표, 실제 파일,
  자세·배치·도달·포장·관측 경계·사람 variation·참조 실행을 구분해 확인한다.
- [공통 과제 작성 규칙](task_authoring_rules.md)과 [재사용 체크리스트](templates/task_checklist.json):
  다른 과제에도 목표·에셋 권리·layout·동작·관측·실행 증거를 같은 틀로 확인한다.
- [Native 참조 실행과 증거 등록](family_native_reference.md): Pro6000 GPU 0 전용 새 seed/출력 보존,
  setup·전체 참조 실행·영상 실제 디코딩 감사·검증 결과 등록 절차를 구분한다.

닫힌 강체 가방을 사용하므로 목표한 포장 표현은 작업 시간과 명시적 소속 상태를 이용하는 추상화다.
조건을 확인한 실제 작업 commit이 필요하며, 물건을 숨기거나 타이머가 끝났다는 사실만으로 성공하지 않는다.
천·지퍼·가방 내부 접촉 물리를 구현했다는 뜻이 아니다.

## 확인 명령과 실행 상태

```sh
hsb inspect 9501
hsb validate
hsb assets verify
# 저자의 전체 정의 확인; 비공개 파일 경로 등은 실제 모델 입력이 아니다.
hsb inspect 9501 --private
# 이전 최종배치 과제는 명시적으로만 확인한다.
hsb inspect 9501 --legacy
hsb build --legacy --out outputs/historical-final-state
```

현재는 `NATIVE_REFERENCE_VALIDATED_PRIMARY_POLICY`, 일반 모델 릴리스는 `native_ready=false`이다.
run08에서 12개 포장·4개 배송·16개 동일 native ID·현관 바닥/겹침/빈손을 확인했고,
274.6 native초·2,767프레임 영상의 실제 디코딩까지 통과했다.
원본 [독립 감사](../benchmark/scenarios/family_travel_packing_v2/primary_policy_native_audit.json)와
[실행 증거 기록](evidence/family_reference_run08.json)은 그 한 번의 scripted 참조 실행에 한정된다.
Native force-grasp와 운동학적 이동/배치는 참조 시연의 명시적인 추상화이며 접촉 힘을 학습한 제어가 아니다.
기본 `build`는 옛 9501을 새 과제처럼 내보내지 않으며 `run 9501`도 검증되지 않은 일반 실행을 막는다.
전용 guarded 참조 launcher와 모델용 action adapter는 구분한다.
[Qwen 평가 adapter](family_qwen_evaluation.md)와 [세 정책 pilot controller](family_qwen_pilot.md)는
실험용 source가 준비됐으며, 검증된 모델 다운로드·실행 환경을 기다린 뒤 별도 실행한다.
Qwen 27B 실행·학습 결과는 현재 정의에서 0으로 유지한다.
이후 실제 행동을 평가할 때 적절한 대기와 피할 수 있었던 대기, 이른 가방 운반, 잘못된 공급,
작업 순서 위반 및 실행 실패를 구분할 계획이다.
