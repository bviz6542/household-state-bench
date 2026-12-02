# 운동 세션 v2: 물건과 보관 배치

네 운동은 바벨 데드리프트, 덤벨 암컬, 케틀벨 고블릿 스쿼트, 펼친 매트의
요가다. 수건 닦기·물 마시기·쉬기는 운동 사이의 회복 행동으로 구분한다.
기존 v1 결과와 payload는 바꾸지 않았다. 새 배치는 CPU 후보이며 실제 집의
충돌·접근·손 맞춤·support가 아직 통과한 것은 아니다.

## 사용 물건과 원본

[`assets/home_exercise_v2.json`](../assets/home_exercise_v2.json)은 실제 경로와
SHA, 단위·축·크기·라이선스를 묶는다. 이동 가능한 물건은 다섯 개, 펼친
매트는 고정 작업 환경 하나, 새 보관/준비 fixture는 다섯 개다.

| 물건 | 크기 또는 특성 | 초기 위치 → 최종 위치 |
| --- | --- | --- |
| 바벨1개 | 기존 원본 길이2.2m, 두 손 anchor 간격0.6m | 낮은 바벨 받침 → 같은 받침 |
| 덤벨1개 | 기존 ABO 모델, 약25.7×11.4×12.6cm | 낮은 기구 선반의 덤벨 칸 → 같은 칸 |
| 케틀벨1개 | 기존 tevy 모델, 높이26.2cm | 같은 선반의 별도 케틀벨 칸 → 같은 칸 |
| 수건1개 | 기존 GSO의 rigid 접힌 수건 | 깨끗한 수건 테이블 → 사용 수건 바구니 |
| 물병1개 | 새 열린 입구 스포츠 물병, 높이26cm | 물병 테이블 → 같은 자리 |
| 요가 매트1개 | 기존60×180cm, 펼친 rigid 모델 | 매트 작업 구역에 유지 |

바벨·매트·수건은 저장소의 기존 파일을 그대로 참조한다. 덤벨·케틀벨의
보존 패키지 mesh/config/collision 파일을 먼저 byte-exact 복사했다. 케틀벨은
이 원본을 그대로 남기고 별도 v2용 identity-node 파생 모델을 추가했다.
덤벨의 ABO CC-BY4.0 고지와 원본 다운로드·준비 receipt, 케틀벨의 CC0
공식 메타데이터와 기존 receipt는 `assets/sources/home_exercise_v2/original_records/`
에 보존했다. 물건의 설정 질량은 시뮬레이션 파라미터이며 실측 하중이나
Spot의 운반 능력을 검증한 값이 아니다. 덤벨 텍스처의 무게 표시는 판독하거나
질량 근거로 사용하지 않았다.

기존 Microsoft WaterBottle는 단일 mesh에 닫힌 뚜껑이 붙어 있다. 닫힌 병을
마시는 모습을 피하기 위해 해당 원본은 비사용 참고로 보존하고, 별도의
generic open-mouth 물병을 직접 제작했다. 원본을 편집·재라이선스한 모델이
아니다. 새 물병과 fixture의 직접 제작 geometry는 CC0이며 builder와 원본
고지를 보존했다. 뚜껑 조작·액체·섭취량·수건 천 변형은 구현 범위가 아니다.

## 공간 배치 후보

현재 후보는 [`layout_candidate_v3.json`](../benchmark/scenarios/home_exercise_v2/layout_candidate_v3.json)이다.
같은 집102817140의 기존 거실을 바탕으로, 보관 장소는 서쪽 띠,
사람의 요가는 기존 매트 구역, 준비 물건은 매트의 +Z 쪽 55cm 벤치로
나눈다. 기구를 사용 중인 상태와 벤치에 놓인 상태는 별개다. 이 배치는
작업 규칙이나 카메라에 정답을 제공하지 않는다.

원래 `.08m` 바닥 pad와 이전 후보 `layout_candidate.json`은 그대로
보존했다. 이 후속안은 그 위에 사람이 몸을 비틀며 손만 내리는 동작을
요구하지 않도록 작성 단계에서 준비 높이와 위치를 한 번 명시해 바꾼 것이다.
이전 manifest·CPU receipt·문서는 `build/exercise-session-v2/archive/before_ready_bench_v2/`
에 exact bytes로도 보존했다. native 실패 뒤 높이를 바꿔 성공을 찾는 실험은 아니다.

| Fixture | 구조 | Candidate X/Z 중심 | 실제 평면의 로컬 높이 |
| --- | --- | --- | ---: |
| `barbell_rack` | 62cm×240cm의 수평 받침과 뒤쪽 stop | -6.225 / -4.700 | 0.350m |
| `equipment_rack` | 앞이 열린 선반, 두 칸의 독립 물건 자리 | -6.225 / -2.650 | 0.550m |
| `refreshment_table` | 깨끗한 수건·물병용 작은 테이블 | -5.600 / -1.400 | 0.460m |
| `used_towel_basket` | 다리형 열린 수거함, 안쪽 바닥45cm / 테두리70cm | -6.200 / -1.500 | 0.450m |
| `ready_equipment_pad` | 논리 alias 유지; 새 64cm×140cm 평평한 다리형 준비 벤치 | -4.050 / -0.900 | 0.550m |

바벨은 바닥에 임의로 버리는 대신 눈에 보이는 받침 위에 가로로 둔다.
선반에는 덤벨과 케틀벨이 서로 겹치지 않는 자리를 갖고, 깨끗한 수건과
사용한 수건은 별도 가구로 구분한다. 기구를 사용한 뒤 사람이 놓는 지점과
보관 위치도 다르다. 사람과 로봇 모두 동일한 소유·사용·공간 전제 아래
운반하고 정리할 수 있으며, 특정 가구가 특정 배우 전용이라는 규칙은 없다.

새 fixture끼리의 AABB 겹침은 없고, 앞쪽 접근 중심은 fixture 외곽에서
로봇의 선언 반경30cm 이상 떨어져 있다. 바벨 받침의 접근 X는 -5.5이며,
과거 -5.9 위치를 재사용하지 않는다. 이 숫자는 fixture만 대상으로 한 CPU
기하 확인이다. 기존 sofa/TV 등 집 가구와의 교차, 몸 전체와2.2m 바벨의
운반 sweep, 실제 navmesh 경로는 아직 검사하지 않았다. 특히 테이블·바구니와
새 준비 벤치는 실제 집 안에서 확인해야 한다.

## Runtime에 전달하는 좌표 계약

Layout의 물건 `position`은 **회전 적용된 mesh AABB의 바닥 중심이 닿아야 할
세계 좌표**다. native body/COM 원점이 아니다. 실제 import의 render-node와
mesh-to-body 변환으로 위치와 손잡이를 바인딩해야 한다. fixture의
`support_top_world_y_m`와 사람 발의 `floor_y_reference`/`rug_top_y_reference`를
혼동하지 않는다. 기구 선반 높이를 인간 base 높이로 사용하면 안 된다.

Fixture는 runtime에서 STATIC이어야 한다. 바구니 collision OBJ에는 열린
윗면을 가로지르는 판이 없지만, native collision backend가 convex hull로
입구를 닫는지 별도로 확인해야 한다. 위에서 안쪽 바닥으로 향하는 실제
native ray/support 검사 없이 열린 바구니나 released containment를 승인하지
않는다. 새 fixture ID는 실제 생성한 rigid ID에 바인딩하며 예전 episode의
숫자 support ID를 재사용하지 않는다.

새 물병의 mesh 좌표 landmarks는 다음과 같다. node transform은 identity,
config COM은0이며 native 읽기와 대조해야 한다.

```
grip centre       = [0, 0.12, 0]
mouth centre      = [0, 0.26, 0]
mouth outward axis= [0, 1, 0]
mouth inner radius= 0.019 m
```

케틀벨의 보존 GLB에는 X180/Y.262 node transform이 있어서 기존 identity-node
전용 source mapper가 거절한다. 기존 mapper나 원본을 바꾸는 대신, 별도
`kettlebell_baked` 파생 파일에서 정확한 rigid scene transform을 POSITION과
NORMAL에 bake했다. 1,304vertices의 원본 scene과 최대 오차는1.211e-8m,
normal·bounds 오차는0이다. 재질·UV·indices·scale·config bytes는 보존했다.
원본과 이전 staged 파일도 그대로 남겼다.

따라서 raw-accessor 손잡이 후보 `[0,.231,0]`은 baked scene의
`[0,.0309999945,0]`으로 바뀐다. Layout은 source quaternion `[1,0,0,0]`을
명시해 위쪽 손잡이 방향으로 두며, mesh 바닥으로부터 grip 높이는 다시
.231m다. 이 숫자는 native palm 좌표가 아니다. 실제 mesh-to-body 변환,
손잡이 방향, 양쪽 손과 손가락의 fit은 rendered closeup/FK로 검증해야 한다.
덤벨도 중앙 shaft의 mesh anchor와 실제 native palm 방향을 대조한다.

## 실제 완료한 CPU 확인

[`CPU_geometry_layout_checks.json`](../assets/sources/home_exercise_v2/CPU_geometry_layout_checks.json)은
실제 최초 staged mesh/config SHA·경로·scale1, collision OBJ의45개 평면 ray,
14개 초기/최종/준비 footprint, 물건/fixture AABB 비겹침, 열린 물병 입구와
접근 간격 등7개 확인을 기록한다. 별도 metadata 정합성 메모는 기존 v1의
source/home 명칭을 v2 alias로 바꾼 뒤 geometry/config가 그대로임을 연결한다.
Kettle bake 뒤에는 원본 scene 동등성·새 identity-node mapper 수용·원래 UV와
indices의 byte 동일성만 추가 확인했다. 이전 geometry 입력 manifest/layout을
별도 파일로 보존해 예전 검사를 새 데이터 검사로 재라벨하지 않았다.
이것은 작성자 CPU 확인이며 Habitat 실행·동작 품질·force/contact·협업 성과가
아니다. native/model/GPU 실행과 seed 예약은 이 자산 작업에서 모두0이다.

보관 패키지를 재생성하려면 새 output/version을 사용해 source builder에
`--resource-bundle`과 `--equipment-bundle`의 보존 패키지 경로를 준다. 이
버전의 `build_receipt.json`과 기존 산출물은 덮어쓰지 않는다. 마지막 native
검증과 별도 freeze는 ROOT가 수행한다.

## 준비 벤치 후속안의 제한된 CPU 근거

`build_ready_bench_v2.py`가 별도의 CC0 벤치 mesh/collision/config와 새
layout을 만들었다. 원래 pad 파일은 바꾸지 않았다. `CPU_ready_bench_v2_checks.json`은
이 신규 벤치만 대상으로 실제 OBJ 상판 9개 ray, 네 물건의 지지면 footprint와
비겹침, fixture 간 AABB 비겹침, 접근 간격을 확인한다. 서쪽 사람 접근 X=-4.65는
벤치 외곽과28cm, 동쪽 로봇 X=-3.40은33cm 떨어진 후보다.

보존된 R28 초기 native link 길이는 왼팔 약58.85cm, 오른팔 약57.78cm다.
한 값으로 정한 pelvis drop24cm / 정면 hinge30도에서 상판55cm의 네 실제
source-frame grip이 양쪽 팔의 2-link 길이 범위에 들어간다. 가장 작은 바깥
reach 여유는 수건의 오른팔 약5.8mm이며, 넉넉한 실제 grasp 검증이라는 뜻은
아니다. 특히 기존 수건 `[0,0,0]` anchor는 mesh 바닥 가까이여서 물건 중앙을
집는 semantic anchor가 아니다. 실제 source/body 변환·손 접촉 검토가 남아 있다.

같은 저장 anatomy를 새 work stance로 옮긴 뒤 여섯 행동의 각31개 authored
손/팔꿈치 target을 계산하고, 반경3.5cm로 넓힌 팔 segment와 새 벤치 AABB의
교차가 없음을 확인했다. 요가 위치는 유지했고 벤치를 정면 밖으로 옮겼다.
이것은 표본 사이의 모든 연속 자세, 몸 전체, 기존 집 가구, 바닥, navmesh,
실제 FK·도달·그립·영상의 증거가 아니다. 실제 새 scene의 확인 전에는
`NATIVE_PENDING`이며, 이 CPU 계산에서 native/model/GPU 실행은0이다.

보관 위치도 사람이 운반 가능한 작업이어야 하므로 v3에서 바벨 받침35cm,
기구 선반55cm, 수거함 안쪽45cm/테두리70cm로 별도 variant를 만들었다.
물건의 원본 mesh·크기·grip은 그대로다. 기존 v2 파일/manifest/CPU 증거는
`build/exercise-session-v2/archive/before_human_access_v3/`에 보존했다.
테이블과 수거함 사이의 동쪽 접근점이 테이블 내부였으므로, 사람은 테이블과
수거함의 +Z 쪽으로 접근하고 로봇도 수거함에는 +Z 쪽에서 접근한다.

`CPU_human_access_fixtures_v3_checks.json`은 새 세 가구의 상판27개 ray,
7개 초기/최종 footprint, 열린 수거함 안쪽5개 ray와21개 배우 접근점이
모든 fixture의 보수적 반경 확장 AABB 밖임을 확인한다. 가장 작은 여유는
바벨 받침 앞 사람 중심의5mm뿐이다. 실제 집·몸 전체·운반 경로 승인이나
motion V5의 해부학적 도달 검증이 아니다. 특히 바닥의 바벨을 generic
낮은 자세로 집는 문제와, 수건이70cm 테두리를 넘어45cm 안쪽으로 내려가는
실제 경로 검증은 남아 있다. 이 항목을 로봇만 운반하는 우회로 완료 처리하지 않는다.
