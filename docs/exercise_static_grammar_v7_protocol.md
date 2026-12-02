# 운동 v7: 정적인 출력 문법 제약, 사전 선언

원래 v6 파일럿48응답 중18개가 형식 거절이었다. 이를 다른 협업 판단과
분리하기 위해 **생성 단계의 정적 문법 제약 하나만** 바꾼 새 조건을 선언한다.
학습·ActionHead·LoRA·사후 명령 추출/수리·현재 정답 행동 mask는 없다.

항상 다음 여섯 문자열 전체를 허용한다. 물체의 사용 여부, 위치, claim,
사람의 행동에 따라 후보를 제거하지 않는다.

```
SUPPLY_ITEM yoga_block
SUPPLY_ITEM hand_towel
RETURN_ITEM barbell
RETURN_ITEM yoga_block
RETURN_ITEM hand_towel
WAIT
```

고정 tokenizer의 각 문자열 canonical token 경로로 trie를 만든다. 생성된
suffix가 진행한 prefix에서 다음 token을 제한하고, 완성된 행동 뒤에만
실제 generation config의 EOS248044/248046을 허용한다. 여섯 행동은 모두
매 요청의 동일한 trie에 존재한다. forced action prefix는 없다. 이는
자유 생성 뒤에 문자열을 추출하거나 고치는 방식이 아니다.

실제 설치된 Transformers5.24.1의 `prefix_allowed_tokens_fn`을 generate에
전달한다. callback마다 생성 prefix/허용 token을 저장하고, 실제 raw suffix와
EOS·decoded text를 반환한다. 정적 token mask가 존재하므로 새 로그의
`hardmask=true`에는 `STATIC_TOKEN_GRAMMAR_ALL_SIX_NOT_CURRENT_CORRECTNESS`
범위를 함께 기록한다. state-dependent action mask는 false다.

기존 `public_request`를 그대로 호출한다. 추가 wire metadata는 decoder
조건 선언이며, 원래 image/text decoder로 전달하기 전에 제거한다. 모델의
세 이미지·공개 prompt·최근8개 자기 ACK의 전달 방식은 그대로다. 실제
히스토리는 새 행동의 결과로 달라질 수 있다. 장소 caption, 상태 요약,
사람 미래/GT, 도구 의미나 실행기 v6를 바꾸지 않는다.

고정27B/BF16/greedy192suffix/48choices/240native초/같은 원래 layout·goals·
private human policy를 유지한다. 새 seed107200007의 별도 사례이며, 이전
48응답의 중간 world나 픽셀을 맞춘 실험이 아니다. 단일 사례에서 인과적
일반화나 성공 완료시간 향상을 주장하지 않는다. 목표는 형식 문제를
제거해도 준비·재공급·회수·WAIT 패턴이 남는지 관찰하는 것이다.

새 CPU 경계5개가 통과했다. 실제 pinned AutoTokenizer/EOS와 설치 HF
logits processor의19개 prefix도 CPU에서 확인했다. baseline의 저장된
WAIT token 경로가 canonical 경로와 맞고 prompt 경계는 실제 assistant
header 뒤임을 확인했다. 모델 constructor/weights/generation/native/SGD는
이 preflight에서0이며, CUDA는 비가시 상태였다. 이전 baseline 전체나
55GB weights를 다시 감사하지 않았다.

실제 새 GPU 실행은 현재 씻기 parent/server/native의 owned 종료와 공유
kernel flock 해제를 확인한 뒤 한 번만 시작한다. 전체 원본 영상과 actual
request/token-trie trace/ACK/current terminal을 보존하고 성공·예산 미완료·
인프라 중단을 구분한다. 준비/CPU 통과는 모델 결과가 아니며, 실제 결과는
종료 후 별도로 추가한다.

## 실행 중 확인된 통합 오류와 후속 조건

위의 내용은 v7 최초 사전 선언이다. v7은 설치된 GenerationConfig의
`num_beams`/`num_return_sequences` 기본값 `None`을 시작 검사에서 거절해
모델 로드 뒤 요청0/Env0으로 종료했다. v8은 두 값을 명시적으로1로 전달한다.
설치된 Transformers의 두 설정이 모두 GREEDY_SEARCH임을 CPU에서 확인했고,
정적 prefix processor의 expanded-row 계산에 필요한 정수만 명시했다.

실제 v8은11응답을 반환했다. 수건 공급4/블록 공급1/WAIT6, 형식 거절0이며
로봇은 두 물건을 실제 운반했다. 그러나 사람이 수건 작업 뒤 블록 위치를
향하는 중, SDK의 부분 회전 setter가 누적한 행렬 오차로 기존1e-5 검사를
넘었다. 이 사례는 **UNSCORED_RUNTIME_INTERRUPTION**으로 보존한다.
11회 문법 준수는 강제된 출력 조건의 동작 확인이며, 과제 성공이나48회
정확도 증거가 아니다.

별도 v9 실행기는 기존 v6의 명시적인 전체 rigid heading 명령을 사람의
이동·운동 시작·다음 작업 방향·전제 검사 callsite에도 사용한다. 의도한 yaw,
같은 ground, 이동 속도, 동작 순서, FK/손/발/발바닥 검사와1e-5 기준은
유지한다. 측정된 행렬을 정규화하거나 거절된 측정을 고치지 않는다.
따라서 v9는 실행기 변경을 명시한 새 조건이며 v6와 순수 decoder-only
동일 실행기 비교로 해석하지 않는다. 원래 초기 상태의 별도 model0 경로에서
수건 닦기→블록 스트레칭,169바벨+120작업 pose의 기존 검사를 통과했고
36.296native초에 양손이 빈 상태로 종료했다. 이 전제 점검에서는 기구 정리와
전체 과제 완료를 시도하지 않았다.

조건별 정확한 결과와 원본 연결은 후속 결과 문서에서 제시한다. 모든 실패
source/계획/seed/원시는 그대로 보존하며, 이전 사례를 재실행하지 않았다.
