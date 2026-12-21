# Household State Bench

[**12월 21일 실험 결과**](benchmark/evaluation/pilot_20261221/README.md) · 다섯 과제, 세 VLM, 여덟 지표와 CPU 재집계 코드

**현재 연구 목표:** 추가 학습 없는 사전학습 VLM의 협업 벤치마크를 만들고,
실패 원인을 진단해 관측·기억·계획 방식으로 개선한다. SFT/RL은 현재 연구 범위에서 제외한다.
[연구 범위](docs/research_scope.md) · [원본 Qwen27B 발표 요약](docs/class_presentation_summary.ko.md)
아래의 별도 행동 선택기 학습 기록은 과거 탐색 이력으로 보존하며 본 연구의 주 결과와 구분한다.

현재 과제는 **가족 여행 준비·저녁상 준비·운동·귀가 후 개인 씻기·재택 작업 공간 이전**이다.
아래 명시한 버전에서 한 가지 조건의 전체 Habitat scripted 참조 실행을 완료했고, 이후 새 버전의 검증은 별도다.
고정 Qwen27B의 실제 행동과 미완료·실행기 중단·사람이 마무리한 성공을 구분해 기록한다.
손님맞이와 그림 활동은 원래 전달받은 과거 과제로 보존하며 현재 다섯 과제를 대신하지 않는다.

**현재 버전은 연구 개발용 `0.1.0.dev0`이다.** 한 참조 실행의 성공은 모든 행동·사람 정책·배치의
검증을 뜻하지 않는다. 전체 native 준비도에는 미검증 가지와 보존된 오류가 남아 있으며,
이를 모델의 과제 실패와 혼동하지 않는다. 종합 벤치마크 점수나 leaderboard는 제시하지 않는다.

**2026-12-03 정리:** [최신 전체 영상·버전별 상태](docs/scenario_gallery_20261203_v2/README.md). 가족 R19는 새27B 미완료1회다. 최신 full112 저녁상은 실제64응답 뒤 인간 배치 동작에서 실행기가 중단돼 점수를 매기지 않았다. 재택 V5b 참조는 완료됐고 같은 버전 모델은 미실행이다. 새 운동·씻기 V2는 소스·에셋 체크포인트이며 전체 실행은 아직 미완료다.

## 현재 다섯 과제의 실행 근거

| 과제 | 전체 scripted 참조 | 실제 고정 Qwen27B 실행 |
| --- | --- | --- |
| 가족 여행 준비 | [거실 v3·R19](docs/family_livingroom_v3.md): 12개 물건 포장·4가방 현관 도착. Spot이 대기 가방을 작업 자리로 옮기는 private05 한 분담 조건. | [이전 v2 파일럿](docs/family_qwen_pilot_v4_results.md) 3회는 선택 제한에서 미완료. [새 R19 실행](docs/family_livingroom_qwen_r19_actual_v1.md)은64응답 중54WAIT·2공급성공·8거부, 가방1/4 완료 후1200초 한도 미완료. 103.3초 뒤는 별도 passive tail이다. |
| 저녁상 준비 | [full112 참조](docs/dinner_human_motion_v9_full_reference.md): 5재료 준비·두 국그릇·상차림·도구 정리 완료. | [최신 full112 V2 실제27B](docs/dinner_full112_qwen_actual_v2.md):64유효출력·35WAIT·6성공동작·23거부. 이후 인간의 두 번째 그릇 배치 접근 오류로 중단돼 미채점이다. 첫0응답 입력 오류도 보존했다. |
| 운동 | [R28](docs/exercise_reference_r28.md): 기존 바벨 3회·블록 스트레칭·수건 사용과 실제 도구 회수 완료. | [V9 정적 문법 실행](docs/exercise_static_grammar_v9.md):48유효출력·35WAIT·2공급성공·반납0으로 미완료. 새 운동 sessionV2의 성능 결과가 아니다. |
| 귀가 후 씻기 | [H22](docs/personal_hygiene_completion.md): 양치·세안·물기 닦기·보습과 6도구 최종 정리 완료. | [V24 파일럿](docs/personal_hygiene_access_v24.md): 마지막 모델 선택 뒤 적응형 사람이 정리를 마쳐 현재 목표에 도달했다. 모델은 반복 공급했고 반납은 선택하지 않았다. |
| 재택 작업 공간 이전 | [V5b 자연 운반 참조](docs/workspace_natural_carry_v5.md): 낮춘 운반 자세·구분된 저장/도크 동작·착석 작업 재개 완료. | [이전 R15 파일럿](docs/workspace_reference_v15.md)은 남은 시간 진입 규칙에서 미완료였다. V5 모델 실행은 아직 없으며 이전 영상을 최신 성과로 세지 않는다. |

이는 소수 개발 사례이며 같은 버전·시드를 맞춘 속도 비교가 아니다. 참조는 가능한 한 가지 시연으로,
유일한 최적 GT가 아니다. 씻기의 최종 성공은 모델이 종료·정리 판단을 잘했다는 뜻이 아니고,
재택의 보수적 시간 예약 경계는 순수 VLM 계획 실패를 입증하지 않는다. 원본 영상·현재 상태·
실행기 한계·이전 실패는 각 과제 문서에서 구분한다. 현재 평가에는 추가 학습을 하지 않았다.

## 과거 가족 v2와 관측 진단

아래는 보존된 [이전 네 가방 포장 시나리오](docs/family_travel_packing.md)의 실행 기록이다.
사람이 거실 탁자에서 포장하고 로봇이 물건 준비·완성 가방 운반을 보조한다.
가방 4종·내용물 12개의 실제 에셋과 출처, 모션 연결·체크리스트·비공개 사람 순서 예시를 포함한다.
착석 자세 helper·도착한 물건에 적응하는 사람 정책 3종·네 가방 scripted 참조 실행 source를 구현했다.
기본 사람 정책 1회의 [실제 참조 실행](docs/family_native_reference.md)에서 포장 12개·배송 4개를
274.6 native초에 완료했고, 독립 감사 10개와 2,767프레임 영상 실제 디코딩을 통과했다.
일반 모델 릴리스는 `native_ready=false`다. [이미지 기반 Qwen pilot](docs/family_qwen_pilot_v4_results.md)은
192회 추론·성공 0/3, 별도 [현재 native 상태 보조 진단](docs/family_native_state_diagnostic_v2_results.md)도
192회·성공 0/3으로 끝났다. 두 조건의 합계 384회는 평가 호출이며 학습은 0회다.
공통 규칙 누락을 확인해 [두 규칙만 공개한 별도 대조실험](docs/family_public_rules_v1_results.md)도
192회·성공 0/3으로 완료했다. [두 규칙과 현재 상태를 함께 준 조건](docs/family_joint_information_v1_results.md)도
192회·성공 0/3이었다. 첫 사례에서 가방 2개 배송은 부분 진전이다.
네 조건 합계 768회 평가이며 12회 모두 결정 제한에서 미완료로 끝났다. 학습은 0회다.
작은 진단 실험으로 일반적인 벤치마크 성능을 추정할 수는 없다.
추가 [현재 화면 진단 6회](docs/family_observation_probe_v1_results.md)는 모두 응답했으나
JSON 형식 검사에는 통과하지 못했다. 원문의 가방 위치 주장과 가림·판독의 한계를
별도로 기록했고, 이를 추가 과제 실패나 학습 결과로 세지 않는다.
[Qwen 평가 adapter](docs/family_qwen_evaluation.md)와 [세 정책 pilot controller](docs/family_qwen_pilot.md)는
실험용 source와 검증된 모델·runtime을 사용하며 실제 GPU 추론이 확인됐다.
과거 고정 순서 8개와 당시의 다른 과제 정의는 현재 다섯 과제의 실행 근거와 구분해 보존한다.

[완성 가방 대기 탁자와 포장 의자](assets/family_reference_context_v1.json)도 원본 크기의
정적 배경 물체로 포함한다. 과제의 운반 물체 16개에는 더하지 않으며, 현재 배치·착석 검증은
기본 참조 실행 한 번에 한정된다. [영상 표시 규칙](docs/visualization_rules.md)은 실제 전체 뷰와 사람·로봇
추적 뷰, 시연용 진행 표시와 모델 입력의 분리를 정한다. 제공받은 과거 영상은 구성 참고용으로
[확인 기록](benchmark/visualization/reference_inspection.json)만 남겼고 새 네 가방 실행 결과로 사용하지 않는다.

위 과거 실행의 성공을 새 과제나 수정된 버전의 평가 결과로 옮겨 세지 않는다.

## 바로 확인하기

```sh
python -m pip install -e .
hsb validate
hsb inspect 9501
hsb inspect 9501 --legacy
hsb build --legacy --out outputs/historical-final-state
python -m unittest discover -s tests -v
```

Python 3.10 이상에서 CPU만으로 과제 구조를 확인하고 공개/비공개 JSON을 만든다.
이 명령들은 Habitat나 모델을 실행하지 않는다. 새 물체의 좌표를 검증하기 전에는
실행 명령이 중단되도록 했다.

## 이전 최종배치 버전의 규칙 (`--legacy`)

아래는 보존된 이전 버전의 규칙이다. 수정한 가족 여행의 포장 목표와는 구분한다.

- 물체 12개: 일반 물체 10개와 실제 열린 함 2개.
- 현재 상태의 목표 15개: 물체 관계 12개, 함 내용물의 정확한 일치 2개,
  두 에이전트가 물체를 들고 있지 않음 1개.
- 사람과 로봇은 같은 `MOVE`, `PACK`, `WAIT`, `FINISH`를 사용한다.
- 사람 전용/로봇 전용 운반이나 독립 작업 사이의 강제 순서를 두지 않는다.
- 사람에게는 비공개 우선 행동 4개가 있다. 로봇은 현재 모습과 행동을 관측한다.
- 로봇 입력은 현재 사실과 실제 카메라 모음이다. 사람의 미래 계획이나 평가 정답을
  제공하지 않는다. 카메라는 bird view와 외부에서 본 로봇/사람 시점이다.
- 로봇 선택 48회, native 12,000틱. 추론 중 시뮬레이션을 멈추며 `FINISH`는 즉시 종료한다.

닫힌 배낭·캐리어·음식 가방·세면 가방은 구별되는 운반 물체다. 내용물을 숨겨서
포장을 흉내 내지 않으며, `PACK`의 대상은 실제 열린 함 두 개뿐이다.
기존 시연에 있던 조리·설치·타이핑 타이머나 용량 제한은 이번 계약에 포함하지 않는다.

## 문서

- [5개 과제와 에셋](docs/tasks.md)
- [수정한 가족 여행 목표·Sub Goal·체크리스트](docs/family_travel_packing.md)
- [재사용할 과제 작성 규칙](docs/task_authoring_rules.md) · [체크리스트 양식](docs/templates/task_checklist.json)
- [평가·관측 프로토콜](docs/protocol.md)
- [에셋 출처와 가져오기](docs/assets.md)
- [원본 runtime·Qwen 호출·사람 행동 제어 소스](docs/runtime.md)
- [실제 실행 전 필요한 검증](docs/readiness.md)
- [새 물체의 기하 조사와 native 배치 준비](docs/native_authoring.md)
- [영상 표시와 모델 입력 경계](docs/visualization_rules.md)

## 과거 저녁상 개발과 진단

이전 [저녁상 v8 참조](docs/dinner_v8_reference.md)는 냄비를 가스레인지에 둔 채 국그릇 두 개에
국을 담는다. 그릇 운반과 도구 정리는 사람·Spot 모두 할 수 있고, 실제 참조에서는
각자 한 그릇씩 운반했다. 272.6 native초·2,757 전체 프레임으로 완료했고 JSON 검사6개와
전체 디코딩을 통과했다. 모델 평가0이며, 사람·Spot 동선의 시각적 겹침은 미해결이다.

이전 [저녁상 v7 참조](docs/dinner_v7_reference.md)는 국자가 실제 국물 안에 들어가도록 고치고,
사람이 완성된 냄비를 보조 조리대로 옮겨 내려놓는 행동을 시각적 완료 단서로 사용한다.
이후 칼·도마 정리와 사람·Spot 보행 모션을 연결했다. 260 native초·2,631프레임의
전체 scripted 실행을 완료했다. 동적 완료 문구는 없으며, v7 모델 평가는 아직 0회다.

이전 [저녁상 v6 참조](docs/dinner_v6_reference.md)는 실제 오른손 칼·국자 그립과 손가락 굽힘,
재료마다4초 젓기5회·별도25초 조리·사람의 재료/식기 운반을 연결했다.
전체 native 실행은168.696초·1,718프레임으로 완료했다. 모델 평가0인 scripted 참조이며,
손 근접 화면과 원본 동작·시간 기록을 보존했다.

이전 [저녁상 v5 동작 참조](docs/dinner_v5_motion_reference.md)는 칼질 오른손을 8cm 높이고,
당근·양파를 더한 다섯 재료와 실제 국자 젓기 25초를 구현했다. 기본 사람 정책의
전체 native 실행은 119초·1,221프레임으로 완료했다. 동작 확인용 scripted 영상이며
v5 모델 평가는 아직 0회다. 기존 Qwen 평가 결과는 아래 v4 조건으로 보존한다.

별도 [저녁상 v4](docs/dinner_preparation.md)는 기본 사람 정책으로 세 재료의 세척·손질·투입,
같은 냄비 운반과 식탁 물체 8개 배치를 완료했다. 79.8 native초·829프레임 전체 영상과
독립 검사 10개를 통과했다. [조리 전후 원본 검토](docs/dinner_raw_cue_run05_observation.md)에서
가독성이 부족했고, [고정 카메라 setup 검사](docs/dinner_camera_selection_run06.md)도 통과 후보가 없었다.
[추가 고정 조리대 원본](docs/dinner_stove_closeup_run07_08.md)을 [v2 합성 입력](docs/dinner_qwen_v2_pilot.md)에 연결했다.
[첫 실제 Qwen 평가](docs/dinner_qwen_pilot_v1_results.md)는 64회·성공 0/1이었다.
세 재료 전달 성공·중복 요청 거절 1회·WAIT 60회였으며, 전체 763프레임과 입력·영상 검사 8개를 통과했다.
학습은 0회이고 일반 릴리스 `native_ready=false`는 유지한다.
[별도 표면 질문 4회](docs/dinner_surface_probe_v1_results.md)에는 모두 매끈한 표면이라고 답해,
조각이 있는 두 원본도 구분하지 못했다. 따라서 과제 실패를 협업 판단 부족으로만 해석하지 않는다.
[고정 중앙 확대를 적용한 네 질문](docs/dinner_surface_crop_probe_v1_results.md)에서는
조각 있음/없음/있음/없음으로 답해, 사전에 고정한 비블라인드 assistant 참조와 일치했다.
이는 선택한 화면의 관측 진단이다. 이어 [확대 입력의 실제 v3 행동 평가](docs/dinner_native_crop_v3_pilot_v1_results.md)도
64회·성공 0/1로 끝났으며, 행동 순서 64개와 WAIT 60회가 이전과 같았다.
전체 763프레임·첫/마지막 입력 검사를 통과했다.
[사람 행동 순서를 바꾼 두 실제 평가](docs/dinner_human_variants_pilot_v1_results.md)도 각각
64회·성공 0/1로 끝났고, 로봇의 행동 순서가 같았다. 기존 생성형 Qwen은 총 4개 실행·256회 행동 평가이며 추가 학습을 하지 않았다.
[전체 자기 행동 기록과 ACK 의미 설명 진단](docs/dinner_ack_diagnostics_v1_results.md)도
각 2회 모두 WAIT였다. 이는 별도 저장 화면 질문이며 과제 실행 횟수에 포함하지 않는다.
[작은 행동 선택기 학습](docs/dinner_frozen_head_sft_v1.md)은 Qwen을 고정한 채 성공 시연 16개로 100번 업데이트했다.
[별도 실제 평가](docs/dinner_frozen_head_pilot_v1_results.md)에서 학습 조건은 8회 선택으로 완주했고,
제외해 둔 사람 행동 조건은 거절된 행동을 반복하며 64회 한도에서 실패했다. RL이나 일반화 성공 결과는 아니다.
이전 최종배치 버전과 구분한다.

이번에 대체한 실제 모델과 출처 기록은 `assets/payloads/`에 포함한다.
큰 장면 데이터, 기존 원본 에셋, 가중치, 실행 환경, 과거 실험 영상은 외부에서 준비한다.
해당 파일의 출처·해시·설치 조건을 따로 기록한다. 외부 코드와 에셋의 권리는
[LICENSE.md](LICENSE.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 따른다.
