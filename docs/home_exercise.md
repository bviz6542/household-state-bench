# Home exercise reference — 바벨 운동과 다음 기구 준비

## 과제 한눈에 보기

**목적:** 사람이 집에서 바벨3회·블록 스트레칭·수건 닦기를 마치고,
사용한 기구와 수건까지 정리한다. 로봇은 사람이 운동하는 동안 필요한
물건을 준비하고, 사용이 끝난 물건을 회수할 수 있다.

| 구간 | 사람이 실제로 하는 일 | 로봇이 선택할 수 있는 도움 |
|---|---|---|
| 바벨 운동 | 양손으로 같은 바벨을 들고 내리는3회 동작 | 매트 쪽에 블록 또는 수건을 가져오기, 기다리기 |
| 다음 동작으로 이동 | 바벨을 해제하고 운동 구역에서 걸어 나오기 | 실제 해제·퇴장을 확인한 뒤 바벨 회수 |
| 블록 스트레칭 | 블록 앞까지 이동·회전하고 손을 짚어4초간 움직이기 | 아직 필요한 물건 준비, 사용이 끝난 물건 회수 |
| 수건 사용 | 수건 앞으로 이동해 집고, 얼굴 쪽으로 올려4초간 닦은 뒤 내려놓기 | 수건을 사용하는 중에는 가져가지 않고 다른 정리 수행 |
| 종료 정리 | 마지막 동작을 마치고 빈손으로 있기 | 바벨·블록은 기구 구역, 사용 수건은 별도 정리 구역으로 회수 |

바벨을 잠시 바닥에 댄 상태는 반납 허용 신호가 아니다. 사람의 최종
해제와 실제 퇴장이 모두 필요하다. 블록·수건의 비공개 선호 순서는
`block_first`, `towel_first`, `available_first` 세 가지이며, 필요한 물건이
오지 않았을 때 사람이 직접 가져올 수도 있다. 이 변형들의 실제 검증
범위는 완료된 실행 증거와 별도로 표시한다.

처음에는 바벨이 운동 바닥에, 펼친 매트가 옆 준비 구역에 놓인다.
블록은 기구 보관 구역, 수건은 깨끗한 수건 구역에서 시작한다. 현재
정리 목적지는 선언된 바닥 구역이며 세탁통 내부나 수납장 개폐를
시뮬레이션하는 과제가 아니다. 정확한 위치는 동결된 layout JSON에 있다.

성공은 사람의 세 작업 완료, 현재 물체별 정리 위치·받침 확인, 양손
해제와 남은 작업/소유권이 없는 상태를 함께 검사한다. 로봇이 취할 수
있는 유효한 순서는 여러 가지다. 참조 시연은 그중 한 방법이며 유일한
정답이나 최적 정책이 아니다. 모델에는 같은 순간의 bird/human/robot
영상3장과 공개 목표·전체 행동 문법·자기 행동 피드백만 전달하고,
사람의 다음 작업 순서와 참조 정답은 전달하지 않는다.

This task keeps the previously approved **2.2m barbell** and its original
505-frame,30fps,16.8-second,three-repetition positional reference. It is authored
kinematic animation, not captured mocap. Native retargeting preserves that time
axis and measured body/hand/foot deviations on the actual humanoid; it does not
copy21XYZ markers into native quaternion slots or resize anatomy/equipment.

**R28의 전체 참조 시연이 완료됐다.** 사람의 세 작업과 로봇의 두 공급·세 회수,
현재 정리 위치·받침·빈손·남은 작업 없음까지 통과했다. 원본은 56.4초,
564프레임이며 전체 디코딩·원시 정합성과 주요 화면을 ROOT가 확인했다.
[완료 증거와 원본 영상 위치](exercise_reference_r28.md)를 참조한다.
이후 [v6 사람 직접 공급 점검](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_human_supply_repairs_v4_v6.md)은 원래 초기
배치에서 블록 집기·운반·지지 해제까지 통과했다. 이를 사용한 [Qwen27B v6 파일럿](exercise_qwen_low_source_v6.md)은
실행기 오류 없이 48회 선택 예산으로 끝났지만, 사람의 세 운동 뒤 기구 세 개의 정리가
남아 현재 과제는 미완료였다. 로봇은 수건을 한 번 공급했고 정리 명령은 선택하지 않았다.
[과거 17응답 파일럿](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_qwen_pilot_v2.md)의 source reach 중단과
[이전 실패 진단](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_source_pickup_repairs.md)은 별도의 unscored 개발 기록으로 보존한다.
나머지 인간 선호 변형과 모든 합법적 동작 분기는 미검증이므로 global `native_ready`는
여전히 false다. R28 참조와 v6 한 사례를 일반 성공률이나 같은 seed의 효율 비교로 해석하지 않으며,
합법적 인간 직접 운반을 숨기거나 금지하지 않는다.

The current root-operated entry point and measured ground/frame corrections are
documented in [https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_reference_v2.md](https://github.com/bviz6542/household-state-bench/blob/8e76aff9750cb93fbddabe14c3698bf3c060340d/docs/exercise_reference_v2.md). Older launch
interfaces below are retained as development history.

The current prospective v1.1 motion contract retains the original bar path/time,
actual same-ID hand alignment and foot/support checks. Torso targets use native
adjacent landmark lengths; hip-to-head direction is checked within 45 degrees.
Absolute torso-marker offsets are recorded as diagnostics. Earlier failures stay
failed under their original 0.18m marker contract. R19/R20 executed the V18
contract; those historical partial executions remain partial. The later R28
complete-reference evidence is linked above and does not relabel earlier failures.

## Intended flow

1. The human actually approaches the released bar at `lift_zone`, bends, grasps,
   performs all three lift/hold/lower/floor-pause cycles, then releases the same
   bar and stands. A lowered pause stays owned by the human.
2. Meanwhile the robot can bring `yoga_block` or `hand_towel` to `next_station`,
   or wait. A flat `yoga_mat` is already laid out; unrolling is not simulated.
3. After the human's final release/support acknowledgement **and actual departure
   outside the lift region**, the robot may retrieve the bar. Release alone is
   insufficient. Source frame76acquisition and434release occur between10Hz
   samples: the driver explicitly uses source0..504every3,169samples, covering
   the unchanged16.8seconds. The first sampled held/unheld transitions are
   recorded at their actual control ticks;505applied native poses are not claimed.
4. The human performs an authored block-supported stretch and a visible towel
   wipe. Their private priorities may differ. If another useful prop is already
   available it is used; a preferred missing item does not force idle. The third
   policy chooses by actual current human-to-prop distance, with work ID ties.
   An unclaimed missing prop can be fetched with actual human transport.
5. Used equipment is returned: barbell and block to `equipment_storage`, used
   towel to `used_towel_home`. An unused towel return goes to `linen_home` and
   cannot complete wiping. All three work commits, current released supports,
   both empty hands and no pending work/claims/jobs are required at termination.

There may be several valid useful supplies or returns. Offline helpful-action
sets and private policy priorities are not policy inputs. No training, reward,
SFT/RL improvement, real human behavior or optimal scheduling is claimed.

## Resources and current boundaries

[`assets/home_exercise_v1.json`](../assets/home_exercise_v1.json) pins the unchanged
barbell/block/flat-mat payloads and reuses the existing attributed rigid towel.
The original motion NPZ and manifest are preserved. Barbell/block/mat procedural
geometry and the towel's CC-BY4.0 terms are separately recorded; a geometry CC0
declaration does not relicense the authored motion. Its original project-authored
internal-use provenance is retained. No URDF, old CMU clips or old media is
republished here.

Native templates are loaded unchanged, including scale/front/up/COM/collision
settings. Render-node transforms calibrate mesh-to-body mapping. The actual bar
bounds must match its retained raw geometry. If node frames differ, import bounds
disagree, a target is unreachable or support fails, the run stops and retains the
failure. No alternate height, asset, seed, pose or surface is searched.

The native driver uses same-ID **force-grasp** and kinematic attachment. Two fitted
hands on the bar are visual/FK constraints, not two independently simulated
force-bearing contacts. A20kg source mass is a placeholder, not measured strength.
The stretch and rigid towel wipe are authored gestures; no tissue/contact force,
cloth deformation, sweat absorption, balance or physiological effect is modeled.

## Explicit native prerequisites and execution

`exercise_native_world.validate_layout()` requires a separately reviewed operator
JSON with these exact fields:

| Field | Meaning |
|---|---|
| `scene_transform_rows` | Rigid row-major4×4 authored-motion→known-house transform; no scaling/reflection |
| `floor_y` | Measured floor height |
| `actor_starts`, `human_lift`, `human_next` | Exact native ground positions and yaws |
| `object_initials` | Exact body-frame pose for all four retained assets |
| `destinations` | Exact object poses by source/staging/final zone |
| `robot_approaches` | Exact navmesh approach per public zone; no route-goal search |
| `support_ids` | Observed allowed native support IDs for each zone |
| `lift_region_xz` | Reserved exercise region, including departure safety margin |
| `grip_anchors_mesh` | Reviewed source-mesh anchors for three movable props |
| `overhead` | Frozen bird-eye camera eye/target |

Also set `schema_version:1` and `scene_id:"102817140"`. Numeric test fixtures are
synthetic validation inputs, **not** a proposed successful house layout. Actual
placement/support, tool readability, humanoid work poses and navigation still
need authoring. Five accepted downward rays out of nine establish the declared
new exercise support contract; the upstream `on` predicate is not modified.

`scripts/run_exercise_reference.py --freeze-plan ...` only makes a CPU candidate
plan, hashing task/shared code, tests, assets, scenario, layout, native URDF,
base motion PKL and source house scaffold. It never takes a GPU lock or imports
Habitat. ROOT must inspect the plan and independent review before execution.

An actual run requires `--plan`, exact `--plan-sha256` and an independent
`--cpu-review` whose `status` is `PASS` and whose `source_sha256` maps every pinned
Python path to its exact digest. A nonblocking kernel flock at
`outputs/operator_records/pro6000_gpu0.lock` protects the whole native lifetime.
The entry point checks the exact Pro6000GPU0UUID,4GiBfree memory, native interpreter
binding and absence of Python overlays. It neither waits/retries nor interrupts
another task. The owner JSON is informational; the flock is the authority.

Use a new seed/output for each separately reviewed run. `prerequisites` mode
measures actual template frames/support and six native poses at source indices
`[0,78,132,186,432,504]` without advancing the world or completing work. The report
explicitly leaves actual grasp/release/carry and full playback pending. A full
`reference` plan must link that report and ROOT's subsequent actual actor/native
exit proof. The latter requires `owned_pid_absent`, `owned_native_children_absent`
and the exact `prerequisite_report_sha256`; a process cannot attest its own absence.

During a full run every attempted action, physical ownership, observed wait,
source timestamp, actual pose residual and current-state support is recorded.
Bar transport checks all intervals with8rotation/translation subdivisions,
8box corners and17shaft samples against actual native rays. This is a **sampled
kinematic swept-clearance check**, not an exact continuous convex sweep or force
simulation. Obstruction/unreachability rejects the reference rather than shrinking
the bar or silently selecting another path. Actual grasp/carry/release and the
full169-sample playback must succeed before a reference terminal can be observed.

## Views, input examples and final validation

The exercise recorder uses shared generic capture/composition and identity-label
helpers; it does not instantiate `FamilyWorld` or use its hardcoded prompt/exporter.
Every initial→final control tick saves three raw images in order **bird,human,robot**,
native timestamps, camera matrices, projected identities, hashes and actual-event
links. The external tracking view is not called a robot-eye camera. The movie is
one **SCRIPTED REFERENCE**, never an invented reference-versus-Qwen comparison.

Task input samples use this task's complete static mission/object-location map
and grammar:

```text
SUPPLY_ITEM <yoga_block|hand_towel>
RETURN_ITEM <barbell|yoga_block|hand_towel>
WAIT
```

Default bird identity labels contain only current known IDs; human/robot images
stay raw. Projection is not occlusion proof. The optional current-caption condition
requires separate native visibility attestations and filters unverified objects;
without them export fails. Private future order, next-work preference, progress,
helpful-action GT and viewer panels are excluded. No exporter sends a model request.

The native result is intentionally marked `OBSERVED_REQUIRES_INDEPENDENT_AUDIT`,
with `native_ready:false`. ROOT still needs actual owned exit, archive SHA/CRC,
current terminal/ACK/motion audit, full video decode, frame alignment and visual
inspection before marking a complete native reference or allowing model evaluation.
