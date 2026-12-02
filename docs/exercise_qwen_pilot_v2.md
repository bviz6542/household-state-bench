# 운동 Qwen27B: 17응답과 런타임 중단 분석

후속 업데이트: [방향 전환만 연결한 v3 진단](exercise_source_pickup_repairs.md)도
EE0 오차 10.0cm로 원래 6.5cm 기준을 초과했다. 발 검사는 통과했지만
grasp는 없었고 추가 27B는 실행하지 않았다. 기존 낮은 reach를 재사용하는
v4는 CPU 후보/계획만 있으며 미배포·미실행이다. 아래 v3 DRAFT 설명은
이 원래 17응답 분석을 작성한 시점의 기록이다.

Qwen27B를 실제 3뷰 입력으로 실행했다. **모델의 과제 성공·실패 점수는 아직
매길 수 없다.** 24초에 사람의 블록 직접 가져오기 경로가 도달 검사에서
중단됐기 때문이다. 중단 전 17응답과 실제 수건 공급은 관측된 결과로
분석할 수 있다. 완주한 R28 scripted reference와 이 모델 실행은 구분한다.

원본 영상은 `artifacts/exercise_qwen_v2/episode/exercise_qwen.mp4`이며 시작부터
중단까지 생략 없는 241프레임/24.1초다. 실제 native 시간은 24초이고,
17개 모델 호출의 응답 wall time 합은 76.553초다. 추론 중에는 native 시간이
멈추므로 영상의 초와 추론 지연을 합쳐 해석하지 않는다.
`artifacts/exercise_qwen_v2/review.html`에서 영상 시점과 모델 원문을 함께
볼 수 있다. 원문 설명은 검증된 내부 사고 과정이 아니다.

| 실제 native 시각 | 모델·실행 기록 |
|---|---|
| 0.096초 | 첫 응답이 설명과 `WAIT`를 함께 출력해 한 줄 문법 거절 |
| 1.096–14.096초 | 주로 `WAIT`; 6.096초 응답도 설명을 붙여 문법 거절 |
| 15.096초 | 첫 유효 운반 선택: `SUPPLY_ITEM hand_towel` |
| 16.896초 | 사람의 바벨 3회와 최종 해제 완료 |
| 20.096초 | 사람이 바벨 구역에서 실제 퇴장 |
| 20.200초 | 블록이 준비되지 않아 사람이 직접 가지러 출발 |
| 23.600초 | 로봇이 수건을 실제 준비 위치에 해제·받침 확인 |
| 23.696초 | 17번째 응답이 설명 도중 192토큰 한도에 걸림, 문법 거절 |
| 24.000초 | 사람이 블록을 집기 전 손을 뻗다가 runtime 도달 검사 중단 |

## 무엇을 확인했고 무엇은 미확인인가

- 문법에 맞는 응답은 **14/17**이다. `WAIT` 13회와 수건 공급 1회다.
  나머지 3개를 마지막 `WAIT`만 추출하는 식으로 수리하지 않았다.
  두 설명 응답은 정상 stop, 마지막 하나는 192토큰 length 종료였다.
- 13번의 literal `WAIT` 시점에는 ACK 이력상 미점유 공급 선택지가 있었다.
  이는 사후 비공개 분석이며 모델에는 전달하지 않았다. 선준비 기회를
  사용하지 않은 관측으로 읽을 수 있으나, 매 순간의 물리 경로 가능성이나
  최적 완료시간까지 반사실적으로 검증한 것은 아니다. 상속된 일반적인
  `wait_observed.reason` 문구를 대기 필요성의 정답으로 쓰지 않았다.
- 첫 공급은 바벨 완료보다 1.8초 먼저 선택됐지만, 물체 해제는 바벨 완료
  뒤였다. 따라서 선제적 준비가 전혀 없었다고 말하지 않으며, 미리 공급을
  마쳤다고도 말하지 않는다. 블록 공급 선택은 없었다.
- 사용 중 바벨을 회수하는 시도는 **0회**다. 이 구간에서 간섭하지 않은
  것은 확인된다. 이후 회수·정체 복구 능력은 runtime 중단 때문에 평가하지
  못했다. 거절된 native 운반 요청도 0회라 반복 거절 후 복구를 측정하지 못했다.
- 첫 원문은 블록·수건이 이미 `next_station`에 있다고 말했다. 실제 초기
  상태는 각각 `equipment_storage`와 `linen_home`이고 공급 ACK도 없었다.
  실제 첫 3뷰와 원시 위치를 대조했다. 다만 이 입력 조건은 물체 ID만
  표시하고 **이름 붙은 source/goal 영역은 그리지 않는다.** 시각 인식,
  영역 grounding, 목표 상태와 현재 상태의 혼동을 인과적으로 분리할 수 없다.
  이를 곧바로 VLM의 순수 시각 실패로 단정하지 않는다.

상세 [분석 JSON](evidence/exercise_qwen_pilot_v2/analysis_summary.json)과
[17개 원문 타임라인](evidence/exercise_qwen_pilot_v2/action_timeline.json)을
보존한다. 하나의 중단된 알려진 집/과제 사례이며 일반적인 모델 성능이나
일반화 결과가 아니다. 다른 seed의 R28 완료시간과 이 24초 중단을 속도로
비교해서도 안 된다.

## 런타임 중단의 좁은 원인 범위

확인된 경로는 `HumanSupply(yoga_block) → source approach → source reach`다.
블록은 여전히 원래 보관 위치에 있고 사람의 블록 grasp ACK는 없다.
`BlockStretch` 작업 자체도 아직 시작되지 않았다. R28에서는 로봇이 블록을
가져왔으므로 이 합법적인 인간 self-supply 경로는 실행되지 않았다.

사람에게 `robot_approaches[equipment_storage]`를 그대로 사용한다. 실제 마지막
이동 위치는 `[-5.9000001, 0.1802000, -4.0]`, 이동 방향 yaw는 2.049145rad다.
블록 쪽 방위각은 -2.034444rad로 약 **126.03도** 차이가 난다. 수평 거리는
0.726722m다. 도착 뒤 물체를 향하는 단계 없이 standing `fit_work`를 시작하고,
이 호출의 pelvis_drop/head_offset 기본값은 0이다. 기존 robot grasp와 사람의
다음 작업 접근에는 별도 방향 전환이 있다.

이 누락은 구체적인 실행 연결 수리 후보다. 하지만 실패 직전 `fit_work`의
손 잔차·발 drift·sole 높이와 전체 native pose가 저장되지 않았다. 어느
수치가 기준을 넘었는지, 방향 전환만으로 바닥 물체에 도달할 수 있는지는
확정할 수 없다. 과거 전체 세계를 정확히 재현했다고 주장하지 않는다.

[읽기 전용 진단](evidence/exercise_qwen_pilot_v2/runtime_diagnosis.json)과
[미실행 repair-v3 후보](evidence/exercise_qwen_pilot_v2/repair_candidate_v3.json)는
다음만 제안한다.

1. 같은 source 접근 위치에서 기존 in-place face/stand 동작을 현재 물체 grip
   쪽으로 연결한다. 기존 0.15rad step/0.015rad 종료 기준을 재사용한다.
2. 원래 도달 검사 직전에 동일한 audit row와 실제 pose를 기록한다. 손
   0.065m, 발 drift 0.045m, sole [-0.015,0.08]m 기준은 유지한다.
3. 새 seed를 별도로 정한 **모델 없는 source-pickup 전제 검사 한 번**으로
   source facing·기존 reach·동일 ID grasp만 확인한다. 실패하면 수치를 보존하고
   멈춘다. 높이·물체·좌표·solver·추가 웅크리기를 바꿔 성공을 찾지 않는다.

이 후보는 **미구현·미동결·미실행**이다. 현재 root 지시에 따라 씻기→재택
GPU 창을 우선하고 운동의 추가 GPU/model 작업은 하지 않는다. 인간의 합법적
self-supply를 금지하거나 action mask로 실패 경로를 숨기지 않는다. 목표·역할·
행동 목록·원래 바벨/스트레칭/수건 동작을 결과에 맞춰 바꾸지 않는다.

## 실행 및 보존

고정 Qwen/Qwen3.8-27B revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`,
BF16/greedy/192suffix/전체 6문법/48선택/240native초 조건이다. 공개 prompt에
WAIT 10tick, 거절 후 같은 idle 간격, 예산을 명시했다. 모델은 현재 이미지
3장과 정적 목표·문법·자기 최근 8개 피드백만 받았다. 선택된 인간 정책,
미래, 추천 행동, reference 정답, viewer progress는 주지 않았다. 학습·SFT·RL은
없고, 공개된 6행동을 상태별로 mask하거나 모델 출력을 수리하지 않았다.

첫 operator는 SDK import 누락으로 Env0/응답0에서 종료했다. 그 원시를 보존하고
실제 Native3.9 binding 경계만 확인한 별도 v2 실행이 이번 자료다. v2 seed는
107200001, parent/server/native PID 1524866/1524872/1525133 모두 종료했다.
부모가 model/native 전체 수명 동안 GPU0 kernel flock을 보유했다.

PC 백업은 394파일/99,192,834B이며 CRC와 전체 manifest SHA, 17개 요청의
PNG→server 수신 해시·suffix/raw text 연결, 241프레임 전체 CPU 디코딩과
주요 6화면을 확인했다. 723개 native raw PNG는 서버에 원본 보존돼 있다.
이 검토는 ROOT 작성자 검토이며 독립 encoder/argmax/물리 재연산은 아니다.
