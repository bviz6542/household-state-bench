# 실제 Habitat 과제 영상 모음 v2 · 2026-12-03

GitHub Release의 `scenario-videos-20261203-v2.zip`을 다운로드해 **전체 압축을 푼 뒤** `gallery.html`을 브라우저에서 여세요. `media/` 폴더를 HTML과 함께 유지해야 합니다. 저장소에는 뷰어 파일만 있고 대용량 MP4는 Release ZIP에 담습니다.

발행 위치: [benchmark-classroom-20261203-v2](https://github.com/bviz6542/household-state-bench/releases/tag/benchmark-classroom-20261203-v2). [이전 v1](https://github.com/bviz6542/household-state-bench/releases/tag/benchmark-classroom-20261203-v1)은 변경하지 않습니다. 이 묶음은 상대 경로이므로 원래 실행자의 로컬 드라이브가 필요하지 않습니다.

| 과제 | 현재 주 reference | 현재 주 27B 영상과 제한 |
|---|---|---|
| 가족 여행 준비 | R19 네 가방·12물건 포장 및 현관 배치 완료 | 같은 R19 본체 64응답 후 미완료. 54 WAIT·공급 성공2·거부8. 103.3초 이후 passive tail은 추가 모델 선택이 아님. |
| 저녁상 차리기 | full112 다섯 재료·두 수프그릇·식기·도구 정리 완료 | **최신 full112 교정 V2 실제64응답**: 35 WAIT·성공6(재료4·접시2)·전제조건 거부23, 형식 모두 유효. 마지막 선택117.496초, passive tail118.496초 이후. 인간 두 번째 그릇 배치 중 native gate 오류로678.496초에 중단: **UNSCORED_RUNTIME_INTERRUPTION, 전체 성공/실패 점수 없음**. |
| 운동 | 기존 R28 완료 | static grammar v9의48응답 후 회수3항목 미완료. 전체6행동 정적 문법 조건이며 freeform과 구분. 새 운동 세션 V2 전체 reference/27B 영상은 아직 없음. |
| 귀가 후 씻기 | 기존 H22 네 관리 작업과 정리 완료 | V24 개발조건64응답 후 사람이 정리를 마쳐 terminal 도달; 로봇 RETURN0회. 확대된 새 V2 전체 reference/27B 영상은 아직 없음. |
| 재택 작업 공간 이전 | **최신 V5b**, 낮춘 운반·착석 작업 재개 완료 | **V5 27B는 미실행**. 주 모델 영상은 이전 V3 R15의53응답·남은 native 시간 gate 미완료 진단. 다른 인간 분기와 개선은 진행 중. |

13개 MP4 가운데10개는 주 reference/모델 플레이어에 표시합니다. 나머지3개는 이전 Dinner V4 모델 영상, 이전 Workspace V4i reference, 첫 최신 Dinner V1의0모델응답·1프레임 입력 오류 영상이며 보존 링크로 표시합니다. 이전 버전의 성과를 최신 버전 결과로 복사하지 않습니다.

**Dinner V2 영상 제목에는 상속된 `SCRIPTED REFERENCE` 문구가 Qwen 모델 평가 표시와 함께 남아 있습니다. 실제64모델 요청과 응답은 원시 기록으로 확인됐습니다. 제목을 고치기 위해 원영상을 편집·재인코딩하지 않았습니다.** 이후 인간 배치 런타임 오류는 Qwen의 정책 실패로 채점하지 않습니다. 678.496초는 성공 완료시간이 아닙니다.

Scripted reference는 가능한 협업 실행 한 가지이며 유일한 정답·최적 경로가 아닙니다. 버전·seed·executor·문법 조건이 다른 영상의 시간을 matched 성능 비교로 해석하지 마세요. 모든 인간 정책/행동 분기는 검증되지 않았고 일반 성공률도 측정하지 않았습니다. 전 과제의 global `native_ready`는 false입니다.

버튼은 저장된 encoded frame index/FPS에 맞춰 이동합니다. native clock과 wall clock은 별도입니다. `gallery.json`의 source-record 식별자는 원시 기록을 찾기 위한 provenance label이며 ZIP에 원시 로그가 전부 들어 있다는 뜻이 아닙니다. 숨은 사고 과정은 재구성하지 않았습니다.

기존 MP4만 복사하며 새 모델/시뮬레이션·영상 재인코딩을 실행하지 않습니다. Workspace R15에는 이전에 viewer 제목만 교정한 기존 파생본을 사용하며 원본도 보존되어 있습니다. ZIP에는 원본 에셋·데이터셋·가중치·비공개 인간 미래 계획을 넣지 않습니다.
