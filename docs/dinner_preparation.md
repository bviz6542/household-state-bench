# 저녁상 준비 v4 — 기본 인간 정책의 native 시연 검증

과거 12개 CPU 검사 영수증은 당시의 원본 workflow·test 소스를
`docs/evidence/dinner_cpu_contract_v1/source_snapshot`에 보존해 검증한다.
새 v5의 선택적 젓기 기능이 추가된 현재 공유 코드는 별도 최신 CPU 검사로 검증하며,
기존 영수증이나 native 실행 기록을 덮어쓰지 않는다.

**사람이 토마토 2개와 감자 1개를 씻고 썰어 가스레인지 위 냄비에 요리하는 동안,
로봇이 재료·식기 준비를 보조한다. 완성된 같은 냄비와 빵·접시 2개·숟가락 2개·냅킨 2개를
주 식탁에 놓아 두 사람의 저녁상을 완성한다.**

이는 [새 시나리오 정의](../benchmark/scenarios/dinner_preparation_v4/definition.json)다.
현재 단계는 **NATIVE_REFERENCE_VALIDATED / PRIMARY_POLICY_ONLY**다.
Pro6000의 물리 GPU0에서 초기 배치 1회와 기본 인간 정책의 전체 시연 1회를 수행했다.
전체 시연은 성공했고 독립 검사 10개를 통과했다. **`native_ready=false`**는 유지한다.
칼질 중 인간 카메라 아래쪽에서 손과 재료가 잘리는 장면이 있어 카메라 가독성 수정·재검증이 필요하다.
다른 인간 정책 두 개, 전체 충돌·겹침 감사, 에셋 권리/의존 준비와 모델 프로토콜은 아직 검증하지 않았다.
기존 9502 정의나 CLI를 대체·등록하지 않았고, 이 시연은 VLM/RL 성능 결과가 아니다.

## 이번에 실제로 확인한 결과

[원본 메타데이터와 SHA 영수증](evidence/dinner_v4_reference_run01/receipt.json)에
초기 배치와 전체 실행을 구분해 기록했다. 사용 seed는 각각 **104620001 / 104620002**다.
**첫 primary run01까지** 기록된 시도는 **2회 = setup 1회 + 전체 reference 1회**, 실패한 native 시도는 0회다.
이 수치는 run01 영수증 당시의 집계다. 이후 카메라 수정용 실행은 별도 영수증·runtime ledger에 기록하며,
이 원본 영수증이나 첫 실행 메타데이터를 덮어쓰지 않는다.

- 전체 작업은 **79.8 simulation 초**이며, 10 fps 영상은 **829프레임**이다.
  시작 1프레임·실행 798프레임·표시된 마지막 화면 유지 30프레임을 포함한다.
  영상 전체 디코딩과 tick0부터 마지막 tick798까지의 metadata 연속성 검사를 통과했다.
- 재료 세 개가 각각 세척·손질·같은 냄비에 넣기를 완료했다.
  냄비 **native ID383**은 조리 시작·완료 때 모두 가스레인지 위였고 이후 Spot이 식탁으로 옮겼다.
- 최종 여덟 물체의 실제 식탁 지지가 모두 참이며, 해제·빈손·닫힌 냉장고/찬장·빈 작업 점유를 확인했다.
  사람은 실제로 `plate_1`, `napkin_2`, `bread_side`의 상차림을 도왔다.
- 매 tick 작업 자세·소유권, 같은 ID의 쥠/해제와 완료 ACK를 사용했다.
  독립 검사는 저장된 native evidence와 영상/metadata를 감사하며, 접촉력이나 원본 픽셀과 코덱 픽셀의
  일치, ACK 진실을 별도 관찰자가 다시 입증했다는 주장은 하지 않는다.

[전체 결과](evidence/dinner_v4_reference_run01/run01/result.json),
[현재 종료 상태](evidence/dinner_v4_reference_run01/run01/terminal_native_evidence.json),
[독립 검사](evidence/dinner_v4_reference_run01/run01/independent_audit.json)를 원본 바이트 그대로 보존했다.
영상·raw PNG·전체 프레임 metadata는 외부 생성물로 유지하고 경로·크기·SHA256을 영수증에 기록한다.
**이 버전의 모델 요청과 학습은 모두 0회**다.

## 물건과 작업 흐름

과제 물체는 총 **11개 인스턴스**다. 원재료 세 개는 각각 준비·손질해 냄비에 넣고,
최종 식탁에는 **냄비 1개 + 접시 2개 + 숟가락 2개 + 냅킨 2개 + 빵 1개 = 8개**가 놓인다.
현재 에셋은 숟가락이며 포크가 아니다. 원재료는 실제 `Tomato_1` 두 인스턴스와 `Potato_1`이다.
달걀이나 다른 재료, 특정 요리의 실제 조리법을 새로 가정하지 않는다.

1. 로봇이 실제 냉장고를 열어 원재료를 집고 닫은 뒤, 사람이 받을 조리대에 내려놓는다.
2. 사람이 원재료를 싱크대로 옮겨 양손으로 잡은 정지 자세로 세척한다.
3. 씻은 재료를 싱크대 옆 도마로 옮겨 왼손은 재료, 오른손은 칼을 잡는 정지 자세로 손질한다.
4. 손질한 재료를 **가스레인지 위 같은 냄비**에 넣는다. 세 재료가 모두 들어간 뒤 조리 시간을 센다.
5. 사람과 로봇은 맡은 일이 겹치지 않도록 찬장을 열어 식기·빵을 꺼내고 닫아 상을 차린다.
   사람은 재료를 기다리거나 조리 중일 때도 가능한 유용한 상차림을 선택할 수 있다.
6. 조리가 끝나면 Spot이 **조리에 쓴 그 냄비**를 가스레인지에서 주 식탁으로 운반한다.

재료별 **세척 → 손질 → 넣기**, 세 재료 뒤 조리, 완성 후 냄비 운반은 의존관계다.
독립 재료의 처리 순서와 상차림 담당자는 정답 행동열로 고정하지 않는다.
기존 시연의 인간 담당 네 물건을 새 성공 조건으로 강제하지 않는다.

## 확인할 Sub Goal

| 목표 | 필요한 현재 상태/실행 증거 |
| --- | --- |
| 재료 준비 | 재료 세 개 모두 세척·손질 완료 |
| 재료 넣기 | 씻고 손질한 세 개의 실제 재료 ID를 같은 냄비에 넣은 기록과 현재 소속 |
| 조리 | 같은 냄비가 조리 동안 가스레인지 위에 있고 조리 완료 |
| 두 사람 상차림 | 같은 완성 냄비를 포함한 여덟 물체가 현재 식탁에 놓이고 해제됨 |
| 마무리 | 냉장고·찬장 닫힘, 두 주체 빈손, 진행 중 손질·운반·물체/문 점유 없음 |

기존 시연의 작성 값인 **재료당 세척 5초·손질 4초, 세 재료 뒤 조리 8초**를 초기 정의에 유지했다.
실제 조리에 필요한 시간의 측정값이 아니다. 이번 정의에서 시간 제한·큐 용량·새 음식 종류를
동시에 추가하지 않는다.

## 사람 행동과 관측 경계

[비공개 우선순위 세 개](../benchmark/scenarios/dinner_preparation_v4/private/human_variations.json)는
가능한 재료를 하나씩 마무리하기, 도착한 재료 세척을 먼저 모으기, 재료 손질과 상차림을
균형 있게 하기다. [의미 상태기계](../src/household_state_bench/dinner_workflow.py)에서
실제로 다른 가능한 작업을 선택하며 CPU 검사 12개를 통과했다.
**첫 번째 정책만 Habitat reference 1회가 성공했다. 두 번째·세 번째 정책은 native 0회**이며,
정책 비교·학습·일반화 평가는 아직 하지 않았다.

선호하는 재료가 아직 없으면 다른 가능한 유용한 일을 고른다. 이미 끝났거나 다른 주체가
들고 있거나 맡은 물건은 건너뛴다. 가능한 일이 없을 때만 실제 대기를 기록한다.
예정된 우선순위와 실제 수행·대기 로그는 분리한다. 선택된 정책·미래 순서·다음 선호 물건·
평가 정답을 로봇의 프롬프트, 현재 캡션이나 영상 라벨로 주지 않는다.

## 모션과 물리 표현의 범위

[기존 모션 연결](../benchmark/scenarios/dinner_preparation_v4/motion_bindings.json)은 native reach/FK로
맞춘 양손 싱크대 자세와 재료/칼 정지 자세다. 새 세척·칼질 모캡이나 실제 절단 메시가 아니다.
세척 완료 시 `is_clean`, 손질 완료 시 의미적 손질 상태를 갱신한다. 냄비에 들어간 원재료는
동일 ID를 유지한 채 시각적으로 숨기고 소속을 추적했던 기존 표현을 명시한다.

냄비의 내용물은 도식적인 채움/장식이며, 색깔로 새 재료를 주장하지 않는다. 김은 작은 리본
두 개가 움직이는 시각 효과다. 물·절단·열·액체·접촉력이나 실제 요리 품질을 검증하지 않는다.
이번 기본 정책 실행에서 실제 손/목표 거리, 음식·칼 자세, 문 내부 배치, 가스레인지 지지와 소유권을 기록했다.
이는 해당 정지 자세와 실행의 증거다. 모든 접촉·운반 여유·쌍별 물체 겹침을 검증한 것은 아니다.

## 보존 자료와 남은 작업

- [과거 v3 연결](../benchmark/scenarios/dinner_preparation_v4/historical_reference.json)은
  [vendor 원본 보존 묶음](../vendor/prototypes/dinner_preparation_v3/SOURCE_MANIFEST.json)을 해시로 고정한다.
  소스 **7개**, 실행 메타데이터 **10개**를 원본 바이트 그대로 보존했다.
- 과거 실제 run02는 장면 **102817140**, 새 초기화용 episode536 scaffold를 사용했다.
  **88.1초 작업 + 3초 마지막 화면 유지 = 91.1초, 911프레임**의 연속 시연이었다.
  같은 냄비 ID383을 Spot이 옮겼고 사람은 `plate_2`, `spoon_2`, `napkin_1`, `bread_side`를 운반했다.
- 보존된 **v3** `DinnerConfig` 기본값에는 달걀과 8/6/20초가 남아 있지만,
  **과거 실제 실행은 토마토 두 개·감자와 5/4/8초로 덮어썼다**.
  새 v4 상태기계 기본값과 실제 run01은 모두 토마토 두 개·감자와 5/4/8초다.
- [외부 에셋 영수증](../benchmark/scenarios/dinner_preparation_v4/external_asset_manifest.json)은
  사용한 템플릿 **5종·의존 파일 17개**, 생성된 시각 소품 **22파일**의 출처·해시를 기록한다.
  원본 영상, 새 외부 메시, 장면 데이터나 humanoid motion PKL은 복사하지 않았다.
  이 해시 영수증은 원본 파일 동일성 자료이며, 배포권이나 완전한 외부 설치의 증명이 아니다.
  에셋의 출처·라이선스·전체 의존 준비 항목은 아직 `PENDING`이다.
- [체크리스트](../benchmark/scenarios/dinner_preparation_v4/checklist.json)는 이번 기본 실행의
  작업/쥠/해제·정지 자세·최종 상태 검증을 구분해 통과 처리한다. 전체 배치 충돌·겹침,
  카메라 가독성, 나머지 두 인간 정책과 모델 입력 경계는 계속 `PENDING`이다.

체크리스트는 [공통 과제 템플릿](templates/task_checklist.json)의 `checks`와
`PENDING/PASS/FAIL/BLOCKED/NOT_APPLICABLE` 상태를 사용한다. 현재 `PASS`는 목표 정의 검토,
선언한 물체/영수증 개수, 과거 자료 보존과 실제 기본 정책의 native 작업 증거 범위에 한정한다.
전체 단계는 `NATIVE_REFERENCE_VALIDATED`이지만 `PRIMARY_POLICY_ONLY`, `native_ready=false`다.
전이 계약은 별도 [CPU 검사 영수증](../benchmark/scenarios/dinner_preparation_v4/cpu_contract_validation.json) 범위에서만 `PASS`다.
기존 CPU 영수증의 native 0회는 **CPU 검사 당시의 범위**로 그대로 보존한다.
새 native 결과는 별도 영수증에 연결하며, 이를 과거 CPU 검사 결과에 소급하지 않는다.

`python scripts/validate_dinner_draft.py`로 선언한 물체·최종 목표·비공개 초안과
보존한 과거 파일·CPU 상태기계·실제 run01 메타데이터와 체크리스트의 해시를 확인할 수 있다.
이 명령 자체가 native 작업을 다시 실행하거나 외부 영상을 다시 디코딩하지는 않는다. 외부 에셋을 설치하거나
시뮬레이터·모델을 실행하지 않는다.

## 분리된 새 실행 경로

`scripts/run_dinner_reference.py`는 새 출력·명시적 seed·정책·작성 시간을 고정하고,
Pro6000 GPU0 UUID와 공통 kernel flock을 확인한다. 기존 설치/공식 데이터는 수정하지 않고
해시를 검증한 과거 helper를 자식 프로세스 안에서만 불러온다. 새 어댑터는 로봇이 재료를
조리대에 **실제로 해제**하고, 사람이 각 재료를 집어 작업하는 방식이다.

세척·손질은 매 tick 실제 소유권/정지 자세 증거가 필요하다. 시간만으로 완료되지 않으며,
같은 재료의 해제·지지 및 세척 상태를 확인한 후 완료 ACK를 보낸다. 조리는 같은 냄비의
가스레인지 지지와 세 재료 소속 증거가 있는 시간만 누적한다. 최종 성공은 현재 여덟 물체 지지,
빈손·닫힌 문·소유권과 같은 냄비 ID를 다시 관측해야 한다.

`scripts/audit_dinner_reference.py --out <새 실행 폴더>`는 전체 mp4를 디코딩하고
tick0부터의 프레임 수·세 카메라 metadata·명시적 마지막 화면 30프레임·원본 소스·종료 상태를 검사한다.
실제 run01 영상은 이 독립 검사 **10개를 통과**했다. 다만 encoded 칼질 인간 화면의 아래쪽 잘림이 확인되어
카메라 가독성 gate는 보류한다. 시연 성공과 카메라·모델 평가 준비를 구분하고, 수정 후 별도 seed로 검증한다.

## 추가 카메라 검증과 최신 전체 영상

위 run01의 원본 기록과 당시 두 번의 집계는 보존했다. 이후의 별도
[실행 원장](evidence/dinner_v4_camera_run03/engineering_ledger.json)은 setup 1회,
같은 기본 인간 정책의 전체 참조 실행 3회, 의도적으로 25초에서 끝낸 카메라 probe 2회를 구분한다.
이 여섯 engineering 실행을 인간 정책 6종이나 모델 성공률로 세지 않는다.

최신 run03(seed104620006)은 같은 79.8초 작업·전체 829프레임으로 다시 완료했고
[독립 검사 10개](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/dinner_v4_camera_run03/independent_audit.json)를 통과했다.
칼질 카메라는 실제 양손·음식·머리 위치를 함께 프레임에 넣고, 몸통이 재료/손을 가리는
후보를 실제 ray 검사로 제외한다. 실제 칼질 120프레임이 새 framing/ray 조건을 만족했다.
싱크대 자세는 기존 카메라 fallback을 유지하며 모든 프레임의 가시성·접촉을 인증하지 않는다.
[동일 tick243의 비교](../benchmark/visualization/dinner_chop_camera_comparison.jpg)는 실제 인코딩 영상에서 가져왔다.

최신 전체 영상은 외부 `outputs/dinner_v4_reference_run03/dinner_reference.mp4`이며,
다운로드 폴더의 `hri-dinner-v4-reference-20261201-v1.mp4`와 SHA가 일치한다.
[세 프레임 시각 검토·전달 영수증](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/evidence/dinner_v4_camera_run03/visual_qa_and_delivery.json)을 남겼다.
카메라 개선은 모델 입력 프로토콜 전체의 검증이 아니므로 `native_ready=false`와 나머지
두 인간 정책·모델 평가 보류 상태는 유지한다. 저녁상 Qwen 실행과 학습은 여전히 0회다.
