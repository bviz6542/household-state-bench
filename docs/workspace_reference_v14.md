# 재택 작업 공간 이전

현재 완료 결과와 한계는 [R15 보고서](workspace_reference_v15.md)를 따른다. 아래 문서는 이전 단계의 보존 기록이다.

공용 테이블에서 하던 일을 전용 책상으로 옮겨 가족이 공용 테이블을 사용할 수 있게 하고, 새 자리에서 업무를 재개한 뒤 남은 케이블까지 정리한다.

## 흐름과 선택

1. 사람이 기존 테이블의 노트북을 이전할 준비를 한다.
2. 사람과 Spot이 노트북·키보드·마우스를 새 책상으로 옮긴다. 준비 중인 노트북에는 작업 lease가 있어 옮길 수 있지만 사람의 준비가 끝날 때까지 기다려야 한다. 키보드와 마우스는 먼저 운반할 수 있다.
3. 사람은 실제 도착해 내려진 기기를 설치·설정한다. 노트북 준비6초, 키보드 설치4초, 노트북 설정6초, 마우스 설치4초의 authored 작업이다.
4. 세 기기가 준비되면 사람이3초간 타이핑 동작으로 사용을 확인한다.
5. 마지막에 USB 케이블을 새 책상의 보관 구역으로 실제 운반한다.

현재 모든 물체가 목적지에 내려져 있고, 사람의5개 작업 ACK가 있으며, 양손이 비어 있고 작업·예약이 남아 있지 않아야 성공이다. 완료 이력을 찍고 다시 물건을 든 상태는 성공이 아니다. 운반은 두 파트너 모두 가능하고 준비·설치·사용 확인은 사람만 한다. 여러 도움을 한 정답 순서로 강제하지 않는다.

| 물체 | 시작 | 역할·최종 위치 |
| --- | --- | --- |
| 노트북 | 공용 테이블 | 사람 준비 후 운반, 새 책상에서 설정·타이핑 |
| 키보드 | 공용 테이블 | 새 책상으로 먼저 운반 가능, 사람 설치 |
| 마우스 | 공용 테이블 | 새 책상으로 먼저 운반 가능, 사람 설치 |
| USB 케이블 | 공용 테이블 | 사용 확인 후 cable_storage로 회수 |
| 모니터·USB 도크 | 새 책상 | 기존 설치 맥락을 주는 고정 물체 |
| 책상2개·의자 | 선언된 위치 | 실제 지지면과 작업 공간 |

논리 물체9개, 고유 템플릿8개다. 출처·라이선스·원래/준비 해시·크기·grip anchor는 [asset manifest](../assets/workspace_relocation_v2.json)에 있다. 노트북은 열린 단일 강체다. 서서 양손을 사용하는 실제 FK/관절 동작과 시간·ACK를 검사하지만 전기·OS·플러그·접촉력이나 실제 인간 작업 시간을 모사한 것은 아니다.

## 모델 입력과 행동

같은 native tick의 전체집 bird, 사람 작업을 보는 외부 human 카메라, Spot을 추적하는 외부 robot 카메라3장을 쓴다. robot 카메라는 눈 센서가 아니다. Bird에는 현재 위치의 물체 ID를 표시하고 다른 두 장은 raw다. 공개 목표·전체 고정 grammar·실제 자신의 최근8개 피드백만 전달한다. 선택된 사람 정책·미래 순서·시연 progress·정답 도움 집합은 제외한다.

```text
MOVE laptop new_desk
MOVE keyboard new_desk
MOVE mouse new_desk
MOVE usb_cable cable_storage
WAIT
```

MOVE는 이동→손 뻗기→동일 ID 집기→운반→놓기→팔 회수의 매크로다. 모델이 연속 관절을 제어하는 과제가 아니다. 거절·잘못된 출력은 수정하지 않고 별도의 실제 WAIT50구간으로 처리한다. 한 에피소드 예산300 native초, 최대64선택, greedy192suffix tokens, thinking=False다. 추론 대기에는 native 시간이 정지한다.

## 확인된 결과와 현재 보완

[R13 증거](../benchmark/evidence/workspace_reference_r13_v1/summary.json)의 scripted reference는 **200.0 native초,5개 작업·4개 운반·최종 현재 상태까지 완주**했다. tick0부터2000까지 매 tick과 별도 마지막 정지화면20개, 총2021프레임의 실제 Habitat 영상이다. 원본 전체 CPU디코딩·CRC·해시와 실제 ACK/ID/현재 지지 상태를 대조했다. 사람5개 작업의 중간 화면과 마지막 구성을 ROOT가 확인했다. 이는 하나의 가능한 유효 시연이며 유일한 최적 GT가 아니다.

첫 Qwen27B 실행은51응답 후 사람의 키보드 집기 경로 보간 검사에서254.296초에 중단됐다. **이 실행은 모델의 최종 과제 실패 점수로 쓰지 않는다.** 기록상 노트북 이동21회는 모두 거절됐고 WAIT29회·설명문이 섞인 응답1회가 있었으며 로봇의 성공한 운반은 없었다. 마지막 WAIT는 끝나기 전 중단됐다.

R14는 이 런타임 문제를 보완하는 후보이다. 사람의 원래 목표점·FK solver·관절 보간 곡선은 유지하고, 양손·발·몸통·관절의 실제 FK 변화로 한 번 정한 구간 수를 검사한다. 저장된 원래 자세에서 실패 구간과 수정 경로를 검증한 뒤 새 시드의27B 한 번을 실행한다. 기존 완주 시연에는 사람 운반 reach가0회여서 해당 수정 분기를 사용하지 않았다. 원래 로봇 운반 함수·목표·입력/작업 코드가 같다는 별도 source/trace coverage 확인으로 시연을 보존하며 **새 R14 reference나 새 paired-seed 실험을 했다고 부르지 않는다.**

현재 사람 행동 variation3개는 작성됐지만 전체 native 검증은 primary prepare_first 조건에 한한다. 한집·한 정책·작은 개발 사례이며 일반화/모델 계열 전체의 성능 결론이 아니다. 조명 구조의 부분 가림, bird label 밀집, 대기 카메라의 TV 가림이 남는다. 실제 모델 처리 크기는 bird1152×864/human·robot768×384이고, CPU로 첫 입력2044IDs/grid와51개 suffix decode를 확인했다. Runtime pixel buffer/GPU encoder를 독립 재계산한 것은 아니다.

## 실행·증거 위치

실행은 Pro6000 물리GPU0의 커널 flock 한 그룹으로 조율한다. Native3.9와 모델3.12를 분리한다. 테스트한 R13 source commit은58b8b8c, 수정 후보 R14는d61b44d다. 각 worker는 exact source/asset/runtime/seed/control plan과 parent FD를 요구하므로 임의의 source 변경으로 과거 plan을 재사용할 수 없다.

- 유효 전체 시연: `outputs/workspace_reference_r13/workspace_reference.mp4` (Pro의 frozen workspace-useframe-v3-r13)
- 첫 중단 모델 영상: `outputs/workspace_qwen_r13/workspace_reference.mp4` (같은 repo; 제목은 QWEN27B)
- 실제 모델 입력: 각 case의 `model_inputs/decision_0000/` 및 후속 decision 폴더
- 원시 요청·응답·IDs: `policy_transport/model_call_*/`
- 전체 source/plan/ACK/current state/종료·PC 보존 해시: 위 evidence manifest와 외부 archive

큰 영상·raw frames·dataset·weights는 저장소에 넣지 않는다. SFT/RL/8B 실행은 없다. 과거 9505 최종배치 과제와 R9/R10 실패는 역사 자료이며 이번 준비–설치–사용–정리 과제를 대체하지 않는다.
