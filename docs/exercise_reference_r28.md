# 운동 시나리오: 전체 Habitat 참조 시연

고정된 한 장면에서 **사람의 바벨 3회 → 블록 스트레칭 → 수건 사용**과
로봇의 도구 준비·회수를 끝까지 실행했다. 2026-12-02 R28의 마지막 현재
상태에서 세 작업 완료, 물체별 정리 위치와 받침, 두 행위자의 빈손,
남은 작업·운반·소유권 없음, 사람의 운동 구역 퇴장을 확인했다.

영상은 시작부터 종료까지 생략 없는 실제 Habitat 기록이다. 563번의
제어 구간과 초기 화면을 포함한 564프레임, 10fps, 재생 길이 56.4초다.
실제 native 경과 시간은 56.296초이며 재생 시간과 구분한다.

| 실제 native 시각 | 관측된 완료 |
|---|---|
| 9.096초 | 로봇이 블록을 매트 쪽 준비 위치에 해제 |
| 16.896초 | 사람이 원래 바벨 동작 3회와 최종 해제 완료 |
| 18.896초 | 로봇이 수건을 준비 위치에 해제 |
| 25.696초 | 사람의 블록 스트레칭 완료 |
| 32.600초 | 로봇이 사용 끝난 바벨을 기구 구역에 해제 |
| 36.400초 | 사람의 수건 사용·해제 완료 |
| 45.096초 | 로봇이 사용 끝난 블록 회수 완료 |
| 56.296초 | 로봇이 사용 수건 회수, 전체 현재 종료 조건 통과 |

사람은 운동 중이고 로봇은 다음 도구를 준비한다. 바벨의 반복 중 바닥
접촉은 회수 허가가 아니다. 같은 바벨의 최종 해제와 사람이 운동 구역을
벗어났다는 실제 관측 후에만 회수한다. 사용 중인 블록과 수건도 가져갈
수 없다. `SUPPLY_ITEM yoga_block`, `SUPPLY_ITEM hand_towel`, 세 물체의
`RETURN_ITEM`, `WAIT`가 전체 공개 문법이다. 유효한 도움은 여러 가지이며
이 참조 순서가 유일한 정답이나 최적 정책은 아니다.

## 검증과 원본 위치

[scope.json](evidence/exercise_reference_native_r28/scope.json)에 계획·출처·
영상·전체 백업의 해시와 검증 범위를 기록했다.
[현재 종료 원시](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/exercise_reference_native_r28/terminal_current_state.json),
[실제 이벤트](evidence/exercise_reference_native_r28/actual_events.json),
[계획](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/exercise_reference_native_r28/plan_r28.json),
[ROOT 원시 정합성 검사](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/exercise_reference_native_r28/ROOT_full_reference_raw_review_v1.json),
[화면 검토](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/exercise_reference_native_r28/ROOT_visual_review_v1.json)를 함께 보존한다.

- PC 원본 영상: `artifacts/exercise_r28/episode/exercise_reference.mp4`
- PC 전체 원시: `artifacts/exercise_r28/full_reference_r28_v1.zip`
- Pro6000 원본: `task_worktrees/exercise-reference-v28/outputs/exercise_reference_r28/`
- 실행: GPU0, seed `107100023`, 종료 PID `834142`, Env 생성·정상 닫힘 확인
- 전체 백업 1,837파일/873,082,685B의 CRC·manifest SHA 통과
- 전체 564프레임 CPU 디코딩 및 연속 tick·시간 메타데이터 확인
- 매 순간 3개 raw 카메라 이미지와 7개 공개 입력 예시 보존
- 주요 시각 8장의 실제 인코딩 화면에서 바벨·블록·수건 작업과 정리 확인

이 검토는 **ROOT 작성자의 원시 정합성·미디어 검토**다. 독립 동료 감사나
물리·모델 forward 재실행이라고 부르지 않는다. 실행 당시 원시 result의
pending-audit 필드는 수정하지 않았다. 저장소의 새 준비 상태는 그 이후
완료된 검사에 근거한 메타데이터이며 목표·물체·동작 규칙을 바꾸지 않는다.

## 남은 범위

이 R28에서 실제 통과한 것은 `block_first`와 참조 로봇 순서 하나다.
`towel_first`, `available_first`와 모든 합법적 동작 분기는 아직 검증하지 않았다.
후속 [v6 사람 직접 공급 점검](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_human_supply_repairs_v4_v6.md)은 원래 초기
배치에서 블록 집기·운반·지지 해제까지 통과했다. 이 수리를 사용한 별도
[Qwen27B v6 파일럿](exercise_qwen_low_source_v6.md)은 실행기 오류 없이 48선택 예산으로
끝났지만, 사람의 세 운동 뒤 세 물건의 정리가 남아 과제 미완료였다. 한 seed의 개발 결과이며
R28과 짝지은 효율 비교나 일반 성공률은 아니다. 과거 [17응답 파일럿](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_qwen_pilot_v2.md)은
인간 source reach 런타임 오류로 중단된 unscored 기록으로 보존한다.
Global `native_ready`는 여전히 false다. 학습·SFT·RL·8B 실행은 하지 않았다.

원래 2.2m 바벨과 505프레임/30fps/16.8초의 authored 동작을 유지하고,
native 10Hz에서 선언된 169샘플을 실제 적용했다. 하나의 집계 set ACK가
세 반복을 검증하며, 505개의 native 프레임이나 세 개의 별도 set ACK를
주장하지 않는다. 스트레칭과 닦기는 관측 가능한 authored 동작이다.
force-grasp/kinematic 제어이므로 실제 근력·힘 접촉·균형·천 변형의 검증은
아니다. 수건과 정리 받침은 강체이며 세탁통 내부를 모델링하지 않는다.

카메라는 같은 현재 세계의 bird/human/robot 외부 시점이다. 닦기 후반과
대기 자세에서 가구가 하체를 일부 가리고, 작은 overhead ID가 겹칠 수 있다.
projection은 물체가 가려지지 않았다는 증거가 아니다. 원본 장애물과
가림을 보존했으며, 영상 우측 표시 패널은 모델 입력에 포함하지 않는다.
