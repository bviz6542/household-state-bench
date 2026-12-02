# 인간의 블록 직접 집기: 별도 수리 조건과 확인된 한계

원래 Qwen27B 파일럿의 17응답/24초 runtime 중단은 그대로 미채점 보존한다.
이후 모델 없이 확인한 v3 진단도 손 도달 기준을 통과하지 못했다. **집기
조건을 통과해야 한다는 사전 규칙에 따라 추가 27B 파일럿은 실행하지 않았다.**

## v3: 방향 전환만 연결한 실제 한 번의 진단

새 seed107200002/PID1565792에서 같은 블록과 source 접근 위치를 사용했다.
기존 in-place face/stand를 집기 전에 연결하고, 손 목표·원래 FK solver·판정
기준을 유지했다. 원래 검사 직전의 audit와 joints/base/offset을 별도 저장했다.
새 조건의 초기 standing pose에서 시작한 component 검사이며, 예전 전체
world/동작 이력을 정확히 replay한 것은 아니다.

15번의 방향 전환 후 물체 방위와의 잔차는 0.000001306rad였다. 손 뻗기
보간 7/8 지점, tick23/2.296native초에서 다음 결과로 멈췄다.

| 검사 | 실제 수치 | 판정 |
|---|---|---|
| 집는 손 EE0 목표 오차 | 0.100063612m | 원래 0.065m 초과 |
| 다른 손 EE1 목표 오차 | 0.004777864m | 원래 기준 이내 |
| 발 anchor 최대 drift | 1.8626e-9m | 원래 0.045m 이내 |
| 발바닥 최저 world Y | 0.003199239m | 해당 바닥 기준 [-0.015,+0.08]m 이내 |
| 같은 블록 grasp ACK | 0 | 집기 전 중단 |

EE0 목표는 `[-6.1638422,0.1184536,-3.4111786]`, 실제 손은
`[-6.1221256,0.1895949,-3.4678476]`였다. 목표까지 남은 벡터는
`[-0.0417166,-0.0711413,+0.0566690]`m다. 발 실패가 아니라 손 도달 실패였다는
것은 이 새 진단에서 확인된다. 원래 v2 실패의 미저장 수치를 소급해 채우거나,
사람이 물리적으로 절대 집을 수 없다고 주장하지 않는다.

결과는 `SOURCE_PICKUP_UNSUPPORTED`이고 Env가 닫혔으며 PID는 종료됐다.
모델 호출·추가 물체 높이/좌표/solver/seed 탐색은 0이다. 현재 방식에서
**방향 전환만으로 충분하지 않았다**는 음성 결과다.

원본 component 영상은
`artifacts/exercise_source_face_v3/episode/exercise_source_pickup_probe.mp4`
(24프레임/2.4초)다. [원시 수치/검사](evidence/exercise_source_face_v3/ROOT_closed_probe_analysis.json)를
보존했다. 선택된 마지막 실제 화면도 확인했다. 이 fixture에서는 로봇을
초기 위치에 둔 채 사람만 source pose로 배치해 두 silhouette이 겹친다.
이 한계를 숨기지 않으며, collision-free 집기 시연이라고 부르지 않는다.
FK 목적함수는 손/발/머리 항을 사용하며 inter-agent collision을 판정하는
검사는 아니다. 다음 fixture에서는 기존 모델 실행에서 기록된 로봇의
대기 pose를 사전 고정해 이 가림을 분리해야 한다.

## v4 CPU 후보: 이미 검증된 낮은 reach의 몸 오프셋 재사용

v3의 source reach는 pelvis_drop=0/head_offset=0으로 손만 바닥 목표에
보냈다. R28 `TowelWipe`의 reach에는 이미 다음 고정 몸 오프셋이 있다.

```
u = alpha²(3 - 2alpha)
pelvis_drop = 0.30 * u
head_offset = forward * (0.12 * u) + (0, -0.30 * u, 0)
```

[CPU 후보 함수](../src/household_state_bench/exercise_low_source_candidate_v4.py)는
이 상수와 몸 오프셋을 재사용하고, 기존 source primitive가 만든 **손 목표
배열은 그대로** solver에 전달한다. 기존 수건 동작 전체를 그대로 replay하는
것은 아니며, source의 기존 손 보간에 몸 낮추기 프로파일만 연결하는 별도
조건이다. 바벨 3회·기존 stretch/wipe, 원래 물체 위치/크기, 실제 block grip,
역할·문법·prompt·solver·손/발/sole 기준은 바꾸지 않는다.

두 새 CPU 경계 검사는 목표 배열 불변, 원래 strict 거절과 audit 저장,
유한/유계 프로파일을 확인했다. **아직 native worker에 연결·배포·실행하지
않았으며, native 도달 가능성을 증명하지 않는다.** .30/.12는 실패 수치에
맞춰 튜닝한 값이 아니라 기존 R28 reach의 값이다.

다음 좁은 확인안은 [CPU 계획](evidence/exercise_low_source_candidate_v4/proposal.json)에
있다. 새 seed/output은 미지정·미예약이다. 기존 source 접근/방향 전환 뒤
하나의 고정 low-reach 프로파일만 적용하고 동일 ID grasp와 원래 hand/feet/sole
기준을 확인한다. 실패하면 그 수치에서 멈추고 추가 웅크리기·height·pose·
solver·seed 탐색을 하지 않는다. 통과하더라도 원래 carry 진입 전의 즉시
pose.restore를 그대로 둔 채 완전한 운반이 검증됐다고 말하지 않는다.
기존 수건 recover/raise 계열을 재사용해 잡은 물체와 함께 서는 연결과
handoff를 별도로 검증해야 한다. 현재 이 단계는 모두 CPU 제안이며
추가 모델 실행을 시작하는 gate가 아니다.

## 후속 실제 v4–v6 기록

v4/v5의 원래-init 좌표 연결 중단과 v6의 실제 집기–회복–운반–해제 PASS는 [후속 기록](exercise_human_supply_repairs_v4_v6.md)에 보존했다. 위 CPU 제안은 당시의 역사적 상태이며 후속 실행을 대신하지 않는다.

