# Household-State-Bench

[English](README.md) · [최신 실험 결과](benchmark/evaluation/pilot_20261221/) · [과제 설계](docs/tasks.md) · [실행 환경](docs/runtime.md)

**사람이 일을 진행하는 동안 로봇은 지금도 필요한 도움이 무엇인지 계속 판단할 수 있을까?**
Habitat 3.0의 한 집에서 가상 사람과 Spot이 함께 일한다. 사람이 먼저 물건을 옮기면
로봇이 할 일도 달라진다. VLM은 사람의 미래 행동 순서를 모른 채 한 번에 한 가지 행동을 고른다.

## 다섯 과제와 참조 영상

| 참조 영상 | 로봇이 판단할 내용 |
| --- | --- |
| [저녁상 차리기](https://youtu.be/uNRddMeNTwM) | 첫 그릇을 나를까, 사람이 이미 들고 있을까? |
| [가족 여행 준비](https://youtu.be/IEX_gmde4fc) | 필요한 물건을 가져올까, 다 싼 가방을 현관에 옮겨 자리를 비울까? |
| [홈 운동](https://youtu.be/OG2YzC-UUvA) | 세트 사이에 쉬는 중일까, 이제 기구를 치워도 될까? |
| [재택 공간 옮기기](https://youtu.be/-IehxD0hzYw) | 새 책상에 아직 도착하지 않은 물건은 무엇일까? |
| [씻고 잘 준비](https://youtu.be/jMx24bNLTDY) | 수건을 사용 중이라면 잠옷부터 가져올까? |

영상은 미리 정한 정책으로 실행한 참조 사례다. 아래 수치는 별도의 모델 실행에서 측정했다.

## 2026년 12월 실험

Qwen 27B, Kimi-VL, GPT-6 Astra로 다섯 과제를 평가했다. 최종 15건 모두 목표를
달성했지만 세 건에서는 사람이 모든 물건을 옮겼다. 과제별로 고른 15개 변화 시점 중
여섯 건에서 로봇이 적절하게 대응했다. 일곱 건에서는 기회를 모두 놓쳤고, 두 건에서는
상황이 바뀌기 전에 로봇의 판단 횟수가 소진됐다.

[여덟 지표 결과](benchmark/evaluation/pilot_20261221/episodes.csv) ·
[판단 시점별 기록](benchmark/evaluation/pilot_20261221/transitions.csv) ·
[저녁 준비 비교](benchmark/evaluation/pilot_20261221/dinner_comparison.csv) ·
[여행 준비 재실행 대조](benchmark/evaluation/pilot_20261221/packing_replays.csv)

여행 준비 두 건에서는 로봇의 마지막 판단 이후 사람이 대기 중인 가방을 옮기고 식탁에
더 가까이 다가갈 수 있도록 수정했다. 각 64개 로봇 명령과 입력을 대조한 재실행 결과를
최종 표에 반영했다. 한 집에서 모델과 과제 조합당 한 건씩 평가했고 실행 조건도 달랐으므로
이 수치로 모델 순위를 일반화하기 어렵다.

## 결과 다시 계산하기

Python 3.10 이상에서 아래 명령을 실행하면 저장된 기록으로 표의 15개 행을 검증한다.
GPU나 모델 가중치는 필요 없다.

```sh
python benchmark/evaluation/pilot_20261221/rescore.py
```

[측정 방법](benchmark/evaluation/pilot_20261221/README.md) ·
[개발 및 테스트](docs/development.md) · [에셋](docs/assets.md) ·
[라이선스](LICENSE.md) · [외부 자료 권리](THIRD_PARTY_NOTICES.md)
