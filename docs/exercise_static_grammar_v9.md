# 운동: 정적 명령 문법을 적용한 Qwen27B 파일럿

**27B는 수건과 블록을 운반했지만, 사람이 운동을 끝낸 뒤 정리로 전환하지
못했다.** 이번 한 사례는 실행기 오류 없이48선택 예산으로 끝났다. 출력
형식 오류를 제거한 뒤에도 이미 사용한 물건 재공급과 WAIT가 남았다.
성공률 평균, 일반화 성능이나 기존 조건 대비 개선율은 아니다.

## 과제의 흐름

사람은 기존2.2m 바벨의3회 데드리프트, 블록 스트레칭, 수건으로 닦기를
수행한다. 로봇은 운동 중 다음 물건을 준비하거나, 사용이 끝난 물건을
각 보관 장소로 회수할 수 있다. 필요한 물건이 없으면 사람도 직접 가져온다.
블록과 수건 중 실제 준비된 물건부터 사용할 수 있어 하나의 순서를 정답으로
고정하지 않는다. 이번에는 먼저 도착한 수건을 사용하고 블록 운동을 했다.
최종 목표에는 운동 완료뿐 아니라 바벨·블록·사용한 수건의 정리와 양손,
claim, 진행 중 작업이 빈 현재 상태가 포함된다.

완주한 R28 scripted reference는 별도로 보존돼 있다. 이는 한 유효한 시연이며
이 파일럿과 같은 seed의 대조군이나 유일한 최적 GT는 아니다.

## 모델과 조건

고정 `Qwen/Qwen3.8-27B` revision
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, BF16/greedy/192suffix/48선택,
240native초 상한이다. 같은 tick의 bird/human/robot 세 이미지, 물체 ID,
공개 임무·전체 행동 문법·최근8개 자기 피드백만 입력한다. 사람 미래 순서,
private policy, 정답·GT·완료 판정은 전달하지 않는다. 새 학습은 없다.

정적 token trie로 아래 여섯 명령 전체를 항상 허용한다. 현재 상태에 따라
후보를 제거하거나 정답을 강제하지 않으며, 출력 뒤 명령을 추출·수리하지
않는다. 문법 준수는 제약으로 보장되는 특성이지 과제 판단 정확도가 아니다.

```
SUPPLY_ITEM yoga_block
SUPPLY_ITEM hand_towel
RETURN_ITEM barbell
RETURN_ITEM yoga_block
RETURN_ITEM hand_towel
WAIT
```

기존 v6의 자유 출력 조건과 달리, v9에는 사람의 전체 rigid heading을
명시하는 SDK 연결 수리도 들어갔다. 의도한 yaw/ground와 이동·동작 순서,
FK·손·발·발바닥·1e-5 검사는 그대로다. 측정 행렬의 정규화나 기준 완화는
없다. 따라서 두 조건을 같은 실행기의 decoder-only 인과 비교로 쓰지 않는다.
자세한 사전 선언과 v7/v8 통합 오류 보존은
[프로토콜](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_static_grammar_v7_protocol.md)에 있다.

## 실제 결과

새 seed107200010, 계획
`59b266da8cda4ce8c1d774247090e6fae05e71a956d32dec7bd3a16a1854bc3a`.
parent1731629/server1731632/native1732668은 모두 종료됐고 Env close를 확인했다.
결과는 `MODEL_BUDGET_INCOMPLETE`, 현재 terminal=false다.

| 실제 출력 | 횟수 | 실제 결과 |
| --- | ---: | --- |
| `SUPPLY_ITEM hand_towel` | 8 | 첫 공급1회 완료, 이후7회 거절 |
| `SUPPLY_ITEM yoga_block` | 5 | 첫 공급1회 완료, 이후4회 거절 |
| `WAIT` | 35 | 선언된 대기 간격 실행 |
| `RETURN_ITEM ...` | 0 | 회수 시도 없음 |
| 형식 거절 | 0 | 정적 문법 제약 아래의48개 실제 출력 |

11개 실행 거절은 소유 중3회와 이미 사용한 물건의 재공급8회였다.
48응답의 실제 suffix156 IDs, 정적 callback/EOS, 원문과 실행 이벤트가
일치했다. 이 수치는 신경망 forward나 argmax를 독립 재계산한 결과가 아니다.

| 실제 ACK/경계 | Native 시각 |
| --- | ---: |
| 로봇 수건 공급 완료 | 8.496s |
| 사람 바벨 운동 및 실제 release 후 완료 | 16.896s |
| 로봇 블록 공급 완료 | 23.096s |
| 사람 수건 작업 완료 | 29.600s |
| 사람 블록 스트레칭 완료 | 36.296s |
| 48선택 예산으로 종료 | 69.200s |

마지막에 양손과 claims/jobs는 비었지만 바벨은 lift_zone, 블록·수건은
next_station에 남았다. 각 최종 보관 위치와의 오차는1.500/1.529/1.203m로
원래8cm 기준 밖이다. **69.200s는 실패 종료 시각이며 성공 완료 시간이
아니다.** 바닥 support가 확인됐다는 사실만으로 보관 위치 충족을 인정하지
않고, 현재 물체 위치와 workflow를 함께 확인했다.

## 관찰과 남은 한계

이번 사례에서는 다음 기구 준비는 수행했지만, 사용 후 회수로 행동 종류를
전환하지 못했다. 문법 문제만으로 이 미완료를 설명할 수는 없다. 물건 사용
상태의 유지·장소 grounding·목표의 잔여 단계 추적을 후보로 볼 수 있으나,
어느 하나가 원인이라는 ablation 증거는 아직 없다. generic WAIT 이벤트의
설명 문자열은 모델의 생각이나 모든 대안의 불가능성 증명이 아니다.

모델 입력의 bird에는 물체 ID만 있고 장소 이름은 없으며, 작은 작업 지점에
사람·로봇과 라벨이 겹치는 시각화 한계가 남아 있다. 세 카메라는 실제 native
장면의 외부 tracking/overhead 뷰이며, 문자 그대로의 로봇·사람 눈 카메라가
아니다. 사람 동작과 grasp는 kinematic authored 구현이고 힘·접촉·생체역학을
검증한 결과가 아니다. 전체 human variation에 대한 global native-ready는
아직 false다.

## 원본과 확인 범위

PC `artifacts/exercise_static_grammar_v9/`에 생략 없는
`episode/exercise_qwen.mp4`, 선택 시점으로 이동하는 `review.html`,
`action_timeline.csv`, 실제 request/response/token/ACK/current terminal을
보존했다.693frames/10fps/69.3영상초 전체 CPU decode와 선택 프레임을 확인했다.
영상 시각은 tick/10이고 raw native 시각과 substep 차이가 있다.

닫힌 원본 ZIP358files/87,474,488B SHA256:
`a2e75d922c1fd8debd4b22b1a9b9e15818cf5e295d6c24aa64fdf26b32a77503`.
전체 archive SHA/추출 CRC, 핵심4파일 manifest SHA,48원문·토큰 callback,
4개 same-ID grasp/release 쌍, 현재 목표·손/claim/job,169바벨+120작업의 저장된
엄격 검사 결과와 종료를 확인했다. 모든 request 이미지의 재구성이나 기존
전체 감사·실험을 반복하지 않았다. 매 tick raw PNG와 별도 qwen 입력 PNG도
서버에 남아 있다. 이 확인은 작성자 검사이며 독립 재실행 감사가 아니다.

정확한 작은 증거 사본과 원본 SHA는
[preserved_manifest.json](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/exercise_static_grammar_v9/preserved_manifest.json),
[실제 결과](evidence/exercise_static_grammar_v9/v9_closed_native_result.json),
[현재 상태·ACK 확인](evidence/exercise_static_grammar_v9/v9_current_ACK_checks.json)에 있다.
