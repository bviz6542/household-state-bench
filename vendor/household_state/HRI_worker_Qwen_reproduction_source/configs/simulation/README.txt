시뮬레이션·과제 설정 전용 묶음입니다.

simulation_task_setup.json: 실제 실행 소스와 고정 plan에서 정리한 유효 설정입니다.
tasks/: 실행 때 사용한 원본 episode JSON을 바이트 그대로 복사했습니다. 초기 위치·물체·목표·의존 조건이 들어 있습니다.
habitat_yaml/: 서버에서 읽은 원본 Habitat/PARTNR YAML 14개입니다. 예제 템플릿의 device/human 설정보다 simulation_task_setup.json의 실제 overrides가 우선합니다.

이 JSON은 설명용 설정 스냅샷이며 기존 실행기가 직접 읽는 새 launcher config가 아닙니다. 원래 실행 소스에는 일부 값이 상수로 고정되어 있습니다.
장면·물체 asset, 모델 가중치, 설치 환경은 포함하지 않았습니다. 선택한 YAML의 모든 상속 의존 파일이 포함된 것은 아닙니다.
모델/LoRA/SFT/RL 하이퍼파라미터는 이 전용 묶음에 포함하지 않았습니다. 원본 과제 goals는 평가·환경용이며 로봇 정책 입력으로 전달하지 않습니다.
