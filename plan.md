# Flamingo Light (CHN4) 3-Simulator 1:1 비교 벤치마크 실행 계획 (`mjlab` vs `IsaacLab-PhysX` vs `IsaacLab3-Newton`)

> **현재 결과 (2026-12-16)**: Newton/Kamino → PhysX 순차 학습이 각각 30,000 step으로 완료됐다. 기존 mjlab 정책은 재학습하지 않았고 identified sim2sim 체크포인트 선별에서는 `flat_s2_20000.onnx`가 종합 1위였다. [현재 코드·실행 안내](lab/README.md), [평가 결과](docs/benchmark_3sim/identified_checkpoint_selection.md). 코드 정리는 공통 배포 로더와 실험 경로 통합에 한정하며 모델·물리·관측·보상 계산과 저장 결과를 보존한다.

> **이전 실행 계획 (2026-12-15 사용자 수정)**: 기존 mjlab `flat_s2_20000.onnx`는 재학습하지 않는다. **Newton 단독 학습 → 완료 후 PhysX 단독 학습** 순서다. 기존 mjlab 원본 체크포인트에서 확인한 **4096 envs, batch 16384, 4 updates/step, gamma .99, n-step 5, seed 42, 30,000 vector steps(122,880,000 transitions)** 및 학습률·네트워크·SAC++ 설정을 새 실행에 적용한다. 저장 설정은 `lab/configs/mjlab_flat_s2_training.json`, 순차 실행은 `lab/run_sequential.py`다. 이전 동시 256-env 실행은 중단하고 `concurrent_preflight_*`로 보존한다. **Actor 69 / Critic 75**는 원본 mjlab의 관측 항목·순서·스케일로 복원했고 75개 채널 변환 대조 오차 0을 확인했다. USD/CHN4 물리 설정 차이가 남으므로 엄격한 전체 조건 동일 비교로 해석하지 않는다. [현재 실행 안내](lab/README.md).

> **이전 단계 — 기존 정책 배포 (2026-12-15)**: SAC++ 학습 연결 전에 mjlab의 기존 **`flat_s2_20000.onnx`**를 IsaacLab-PhysX 및 IsaacLab3-Newton에 추론 배포해 확인했다. 정책 해시 `b08a3e4cecbc3cde83e4fb89b5926e2663d0738eebb5d7a5ad74628ff8084c02`, 배포 설정 `flat_s2_20k.yaml`. 당시 설정의 10초 zero-command 결과는 [배포 기록](docs/benchmark_3sim/policy_transfer.md)에 보존한다. 현재 우선순위는 위의 새 SAC++ 학습이며 기존 ONNX에서 이어 학습하지 않는다.

> **2026-12-15 사용자 결정 — 기존 USD 재사용**: Section 1-2 / Phase 0 / Gotcha 4의 **필수 XML→USD 재변환 지시를 대체**한다. 기존 `v03_0_2` USD를 보존하고 `mj_lab/scripts/benchmark_3sim/prepare_usd.py`로 보정 레이어를 생성한다. 링크 질량은 v73 기준으로 맞추고 관성은 기존 USD 값에 질량비를 적용한다. 기존 CoM·관성축·기하를 유지하므로 **완전한 동일 모델 패리티는 아직 성립하지 않는다**. DR 적용만으로 이 차이가 없어지는 것은 아니다. 숄더 하드 리밋·내장 drive 해제, 기존 4-bar 연결 보존 및 Newton용 메쉬 충돌 API 보정을 포함한다. 자세한 실행법·검증 범위는 [USD 재사용 기록](docs/benchmark_3sim/usd_reuse.md)을 따른다. 엔진 구동/Phase 1 응답 검증은 계속 필요하다. 작업은 현재 `cory` 워크트리에서 진행한다.

> **목적**: 실기 CHN4에서 동정(SysID)한 정확한 물리 모델(`armature=0.040`, `frictionloss=2.0`, `damping=0.45`, **4-Quadrant BLDC Back-EMF `1.65`**, `wheel_kd=0.84`, **`0~15 ms` 지연**, `8.73 kg`)을 기준으로, **완전히 동일한 로봇·관측·행동·보상·도메인 랜덤화·RL 알고리즘** 아래에서 **`mjlab` / `IsaacLab (PhysX)` / `IsaacLab 3.0 (Newton)`** 3개 시뮬레이터의 **학습 속도·수렴 안정성·`sim2sim` 정지/브레이킹/주행 품질·실기 CHN4 전이 성능**을 공정 비교한다.

---

## 0. 워크스테이션 환경 현황 (실제 설치 확인 완료)

| 시뮬레이터 | 물리 백엔드 | 설치 경로 & Python 환경 | 설치된 핵심 패키지 |
|---|---|---|---|
| **`mjlab`** | MuJoCo-Warp 3.11 | `/home/cocel/venvs/mjlab/bin/python`<br>코드: `/home/cocel/Desktop/bjy/wheeled_bipedal_rl` (워크트리: `/home/cocel/orca/workspaces/wheeled_bipedal_rl/cory`) | `mjlab`, `mujoco 3.11.0`, `mujoco_warp 3.11.0`, `warp 1.20.1`, `sacpp` |
| **`IsaacLab` (PhysX)** | PhysX 5 | `/home/cocel/anaconda3/envs/env_isaaclab/bin/python`<br>코드: `/home/cocel/IsaacLab` (`v2.3.1`), 기존 로봇 태스크: `/home/cocel/Desktop/bjy/cocelo-rl-isaaclab` | `isaaclab 2.3.1`, `rsl-rl-lib 3.3.0`, `torch 2.7.0+cu128`, `lab.cocelo 2.2.0` |
| **`IsaacLab 3.0` (Newton & PhysX)** | Newton (`Kamino` / `MJWarp`) & PhysX | `/home/cocel/IsaacLab3/.venv/bin/python`<br>코드: `/home/cocel/IsaacLab3` (`scripts/reinforcement_learning/train.py`) | `isaaclab 42.3.2`, `isaaclab_newton 13.0.0`, `newton 1.8.0.dev0`, `isaaclab_physx 10.0.3`, `mujoco_warp 3.15.0`, `mujoco-usd-converter 0.7.0`, `rsl-rl-lib 5.5.1` |
| **공통 평가기 (`sim2sim`)** | CPU MuJoCo 3.2.7 + ONNXRuntime | `/home/cocel/anaconda3/envs/sdk/bin/python`<br>`python -m sim2sim.flamingo_light.run_sim` | `mujoco 3.2.7`, `onnxruntime`, `identified.yaml` (실기 CHN4 `5 ms` 모델), `nominal.yaml` |

- **GPU**: NVIDIA GeForce RTX 4090 (24 GB VRAM)
- **참고 문서**: 전체 DR 상세 내역은 [flamingo_light_dr.md](file:///home/cocel/Desktop/bjy/wheeled_bipedal_rl/flamingo_light_dr.md), 실기 원본 로그는 `sim2real/flamingo_light/logs/run_20261215_012830_full.csv` (바퀴/정지) & `run_20261215_144731_full.csv` (19회 점프 숄더 동정).
- **⚠️ Git 작업 규칙**: `/home/cocel/Desktop/bjy/wheeled_bipedal_rl`에서 절대 `git merge / reset / checkout` 실행 금지. 수정 및 커밋은 `/home/cocel/orca/workspaces/wheeled_bipedal_rl/cory`에서 진행 후 대상 파일만 복사 동기화. 사용자 요청 없이 `git push` 금지.

---

## 1. 3-Simulator 공통 고정 스펙 (Single Source of Truth)

> 3개 시뮬레이터 간 비교에서 **엔진 외 변수를 0으로 만드는 것**이 최우선이다. 아래 스펙은 단 하나의 스케일·부호·클립도 다르게 구현해서는 안 된다.

### 1-1. 실험 범위 & 알고리즘 통일
- **대상 태스크**: **평지 제자리 정지 + 저속/고속 브레이킹 + 직진/회전 주행** (`flat_s3`, 점프/계단 제외 — 하드웨어 데미지 없이 실기 A/B/C 테스트 가능)
- **RL 알고리즘 (2026-12-15 사용자 확정)**:
  - **3개 엔진 모두 `SAC++` (`mj_lab/sacpp`)로 우선 진행**. PPO는 이번 실행 대상에서 제외한다.
  - **학습 전 필수 수정**: 현재 `mj_lab/sacpp/sacpp/envs/isaaclab.py`는 종료 시 reset obs를 replay의 next obs로 반환한다. 환경에서 reset 직전 Actor/Critic 관측을 캡처하고 wrapper/replay까지 전달해야 한다. `extras["observations"]["terminal"]` 키가 기본 제공된다고 가정하지 말 것. 종료와 timeout의 bootstrap 처리를 mjlab과 동일하게 검증한다.
  - Actor/Critic 구조, obs normalizer, replay/update 비율, 동일 프레임 예산 및 seeds `42, 43, 44`는 실제 SAC++ 기준선 설정을 기준으로 3개 엔진에 통일한다. `30k` iteration만으로 동일 프레임 예산이라고 간주하지 않는다.
  - **실무 제안**: **`IsaacLab 3.0` 한 코드베이스 안에서 `isaaclab_physx` vs `isaaclab_newton`**을 먼저 동일 코드로 돌리고, **`mjlab`**과 비교하면 환경 구현 불일치 리스크가 절반 이하로 줄어든다.
- **Newton 물리 솔버 선택**:
  - **1순위 (`KaminoSolverCfg`)**: Newton 네이티브 **폐루프(4-bar loop-closure FK) 전용 솔버** → 진짜 서로 다른 물리엔진 3종(`MuJoCo-Warp` vs `PhysX` vs `Kamino`) 비교.
  - **보조 대조군 (`MJWarpSolverCfg`)**: `IsaacLab 3.0` 위 MuJoCo-Warp 백엔드 → `mjlab`과의 프레임워크 오버헤드/수치 차이 분리 검증용.

### 1-2. 기준 로봇 기하 & 물리 상수
- **기준 모델**: `assets/flamingo_light_v01_2_2/assets/xml/flamingo_light_v73.xml` (앞쪽 노즈 핀 제거, 숄더 MuJoCo 하드 스톱 `limited="false"`, `sim2sim` `default.yaml`과 100% 일치).
  - *참고*: `cocelo-rl-isaaclab`의 기존 `flamingo_light_v03_0_2_merge_joints.usd`는 **버전이 다르므로 그대로 쓰지 말 것**. 반드시 `mujoco-usd-converter`로 `flamingo_light_v73.xml`을 USD로 변환해 3개 엔진이 **동일한 질량(URDF `5.23 kg`), 관성, 4-bar 링크 길이, 바퀴 반경(`0.076 m`), 캐스터 위치, 충돌 메쉬**를 쓰도록 통일한다.
- **시뮬레이션 주기**: 물리 `dt = 0.005 s` (`200 Hz`), 정책 `decimation = 4` (`50 Hz`, `0.02 s`), 에피소드 길이 `18.0 s` (`900 steps`).
- **기본 자세**: `DEFAULT_SHOULDER_Q = -0.62 rad`, `NOMINAL_BASE_HEIGHT = 0.269 m`.

### 1-3. 관측 공간 (공통 flat 태스크: 69-dim Blind Actor / 75-dim Privileged Critic)
SDK(`sdk/flamingo_light/f4_light_sdk/extensions/observation.py`) 및 `mj_lab/robots/flamingo_light/common/mdp.py`와 **비트 단위 일치**:

- **Actor (`policy`, `23 × 3 history = 69-dim`, flatten)**:
  1. `base_ang_vel` (`3`): scale `0.25`, step noise `±0.20`, episode `angular_bias ±0.05`
  2. `projected_gravity` (`3`): scale `1.0`, step noise `±0.05`, episode `gravity_bias ±0.05`
  3. `velocity_commands` (`3`, `[vx, 0, wz]`): scale `(2.0, 2.0, 0.25)`, noise `0`
  4. `joint_pos` (`4`, `[L_sh, R_sh, L_wh=0, R_wh=0]` minus default `[-0.62, -0.62, 0, 0]`): scale `1.0`, step noise `±0.01`, episode `joint_bias ±0.02`
  5. `joint_vel` (`4`, `[L_sh, R_sh, L_wh, R_wh]`): scale `0.05`, step noise `±1.5`
  6. `actions` (`4`, 직전 정책 출력): scale `1.0`, noise `0`
  7. `wheel_position_error` (`1`, 정지 시 앵커 오차 `±0.30 m` 클립, `radius_scale ∈ [0.97, 1.03]`): scale `5.0`, step noise `±0.005`
  8. `heading_error` (`1`, 정지 시 요 적분 오차, `gyro_bias ∈ [-0.0014, +0.0014]`): scale `2.0`, step noise `±0.003`
- **Critic (`critic`, 노이즈·바이어스 없음, history 없음)**:
  - 원본 mjlab 순서의 상태 27개(heading drift를 heading integral 앞에 배치) + `terrain_scan (32, scale 2.0, clip ±2.0)` + `wheel_clearance (2)` + `foot_contact (2)` + `foot_air_time (2)` + `foot_contact_forces (6)` + `caster_load (4)` = **75**. 마지막 5개 항은 변환 후 clip ±10. 상세 순서·변환은 `lab/common/flamingo_common/critic.py`, 원본 대조는 `lab/check_critic.py`.

### 1-4. 행동 공간 & 커스텀 액추에이터 (CHN4 실기 모델)
- **4-dim Action (`[-1, 1]` 클립)**:
  - **숄더 좌/우 (`a[0], a[1]`)**: `target = clip(-0.40 + 0.48 * a, -0.77, +0.07)` 후 **`brake_shoulder_target(target, q, qd, -0.77, +0.07)`** (`sdk/flamingo_light/f4_light_sdk/extensions/shoulder_guard.py`) 적용.
  - **바퀴 좌/우 (`a[2], a[3]`)**: `vel_target = 10.0 * a` (`±10 rad/s`).
- **액추에이터 (`PacketPd` + 4-Q BLDC Back-EMF, 매 `5 ms` physics substep 계산)**:
  1. `delay ∈ [0, 3]` substeps (`0~15 ms`) 만큼 지연 후 `4 substeps (20 ms)` 주기로 패킷 홀드.
  2. **펌웨어 토크 윈도우 클램프** (패킷 도착 시 1회):
     - 숄더: `center = q + (1.5 / 90.0) * qd`, `target = clip(target, center - 36/90, center + 36/90)`
     - 바퀴: `vel_target = clip(vel_target, qd - 17/1.5, qd + 17/1.5)`
  3. **PD 토크 + 4-Quadrant BLDC Back-EMF 클램프** (매 `5 ms` substep):
     - `tau_pd = kp * (target_held - q) - kd * qd`
     - **4-Q Back-EMF (숄더만)**:
       `lim_pos = max(0, effort - emf_slope * max(qd, 0))`
       `lim_neg = max(0, effort - emf_slope * max(-qd, 0))`
       `tau = clip(tau_pd, -lim_neg, +lim_pos)`
       *(모터링 `tau * qd > 0`에서만 속도에 비례해 토크 저하, 제동/회생 `tau * qd < 0`에서는 `35 Nm` 풀토크 유지)*

### 1-5. Domain Randomization (실기 CHN4 풀 SysID — 3엔진 100% 동일)

| 카테고리 | 파라미터 | 기준값 (`play` / `identified.yaml`) | 학습 DR 범위 | 샘플링 시점/분포 |
|---|---|---:|---|---|
| **숄더 액추에이터** | `kp` | `81.5 Nm/rad` | `×(0.92, 1.15)` → `75.0 ~ 93.7` | `reset`, Log-uniform |
| | `kd` | `1.12 Nm·s/rad` | `×(0.85, 1.38)` → `0.95 ~ 1.55` | `reset`, Log-uniform |
| | `effort` (stall) | `35.0 Nm` | 고정 `35.0 Nm` | 고정 |
| | 4-Q `back_emf_slope` | `1.65 Nm/(rad/s)` | `0.80 ~ 2.20` | `reset`, Uniform |
| | `armature` | `0.040 kg·m²` | `0.018 ~ 0.052` | `startup`, Uniform abs |
| | `frictionloss` | `2.0 Nm` | `0.3 ~ 3.5` | `startup`, Uniform abs |
| | `damping` (viscous) | `0.45 Nm·s/rad` | `0.10 ~ 0.80` | `startup`, Uniform abs |
| **바퀴 액추에이터** | `kd` | `0.84 Nm·s/rad` | `×(0.83, 1.65)` → `0.70 ~ 1.39` | `reset`, Log-uniform |
| | `effort` | `17.0 Nm` | 고정 `17.0 Nm` | 고정 |
| | `frictionloss` | `0.15 Nm` | `0.00 ~ 0.28` | `startup`, Uniform abs |
| | `damping` | `0.042 Nm·s/rad` | `0.00 ~ 0.08` | `startup`, Uniform abs |
| **통신 지연** | `delay` | `1 substep (5 ms)` | **`0 ~ 3 substeps (0 ~ 15 ms)`** | `reset`, Discrete uniform |
| **질량/관성/CoM** | `base_link` 추가 질량 | `+3.5 kg` (총 `8.73 kg`) | `+2.5 ~ +4.8 kg` (총 `7.7 ~ 10.0 kg`) | `startup`, Uniform |
| | 기타 링크 질량 스케일 | `×1.00` | `×(0.88, 1.12)` | `startup`, Uniform |
| | 관성모멘트 스케일 | `×1.00` | `×(0.88, 1.12) × (m_new / m_def)` | `startup`, Uniform |
| | `base_link` CoM 오프셋 | `0.0 m` | `[-0.02, +0.02] m` (`x, y, z`) | `startup`, Uniform |
| **지면/초기/외란** | 지면 마찰 | `0.90` | `0.40 ~ 1.30` | `startup`, Uniform |
| | 초기 `base` 위치/속도 | `0` | `x,y ±0.5m`, `yaw ±π`, `vel ±0.2` | `reset`, Uniform |
| | 초기 숄더 오프셋 | `0` | `[-0.06, +0.08] rad` | `reset`, Uniform |
| | 외부 `push_robot` | 없음 | 매 `10 ~ 15 s`, `vx, vy ∈ [-0.35, +0.35] m/s` | `interval`, Uniform |

### 1-6. 커맨드 & 보상 함수 & 종료 조건 (`FlamingoFlatEnvCfg` 기준)
- **커맨드 (`FlatBrakeVelocityCommand`)**:
  - `lin_vel_x = (-0.55, 0.60)`, `ang_vel_z = (-1.20, 1.20)`, `ramp_rate = 1.0 m/s²`, `yaw_ramp = 2.0 rad/s²`
  - `rel_standing_envs = 0.30`, `rel_straight_envs = 0.35`, `low_speed_prob = 0.28` (`[0.06, 0.22] m/s`), `initial_phase_time = 0.8 s`, `resampling_time_range = (3.0, 5.0) s`
- **보상 함수 (27개 항, `mj_lab/robots/flamingo_light/stairs/stair_cfg.py` `L1879-L1911`와 정확히 일치)**:
  - **속도 추종**: `track_lin_vel_xy_exp` (`2.0`, `std=0.5`), `track_lin_vel_xy_exp_2` (`0.5`, `std=0.25`), `track_lin_vel_xy_exp_3` (`0.5`, `std=0.1768`), `track_ang_vel_z_exp` (`1.8`, `std=0.30`), `track_ang_vel_z_exp_tight` (`0.8`, `std=0.12`)
  - **평지 자세/안정**: `lin_vel_z_l2 (-3.0)`, `flat_ground_airborne (-2.0)`, `ang_vel_xy_l2 (-0.50)`, `flat_orientation_l2 (-8.0)`, `base_height_l2 (-12.0, target=0.269)`, `joint_deviation_shoulder (-0.6)`, `joint_mirror (-1.0)`, `moving_caster_contact (-6.0)`, `moving_flat_posture (-2.5)`
  - **제자리 정지 (`cmd == 0` 전용)**: `zero_command_position_drift (+2.0)`, `zero_command_heading_drift (+1.5)`, `zero_command_wheel_action (-0.05)`, `zero_command_stillness (+2.5, default_sh=-0.62, track_shoulder=True)`, `zero_command_oscillation (-3.0)`
  - **안전 & 스무딩**: `shoulder_limit_penalty (-4.5)`, `excessive_tilt (-4.0, soft_rad=0.50, scale=0.10)`, `base_contact (-4.0)`, `undesired_contacts (-1.0)`, `action_rate_l2 (-0.050)`, `dof_torques_l2 (-2e-5)`, `dof_acc_l2 (-2.5e-7)`, `termination (-200.0)`
- **종료 조건 (3개)**:
  1. `time_out`: `18.0 s`
  2. `bad_orientation`: `tilt > 0.60 rad (34.4°)` (`-proj_grav_z < cos(0.60)`)
  3. `shoulder_pos_limit` (`shoulder_trip`): 매 `5 ms` substep 감시 포함 `q_sh < -0.770` 또는 `q_sh > +0.070 rad`

---

## 2. 단계별 실행 계획 (Phase 0 ~ Phase 5)

### Phase 0. 기준 로봇 에셋 통일 (`XML → USD`) & 기하 검증
- **진행 현황 (2026-12-15)**: 기존 USD 보정 후 PhysX/Kamino 고정·자유 베이스 각각 1초 구동 완료. 4-bar 연결은 유지되나, 접촉/기준 자세 패리티는 미통과 상태. [스모크 결과 및 남은 문제](docs/benchmark_3sim/smoke_results.md)를 먼저 확인할 것. 이후 Phase 0은 문서 상단의 기존 USD 재사용 결정을 따른다.
- **작업**:
  1. `/home/cocel/IsaacLab3/.venv/bin/python`의 `mujoco-usd-converter`를 사용해 `assets/flamingo_light_v01_2_2/assets/xml/flamingo_light_v73.xml`을 USD(`flamingo_light_v73.usd`)로 변환.
  2. 변환된 USD에서 아래 5가지를 자동 스크립트로 확인:
     - 전체 링크 질량 합 = `5.23 kg` (URDF/XML과 `< 1e-4` 일치)
     - `left/right_shoulder_joint`, `left/right_wheel_joint` 회전축 방향·부호 (`q = -0.62`일 때 `base_z = 0.269 m`, 바퀴 하단 `z = 0.000 m`)
     - 4-bar 폐루프 제약(MJCF `<equality><connect>`)이 PhysX(`PhysicsSphericalJoint` / loop joint)와 Newton(`Kamino` loop constraint) 모두에서 정상 로드되며 떨어지지 않는지 확인
     - 숄더 조인트 하드 리밋 해제(`limited="false"`), 충돌 필터(자가 충돌 OFF, 바퀴 실린더-지면 충돌 ON)
     - 4개 캐스터 바디(`FL/FR/RL/RR_caster_link`) 접촉 센서 바인딩 확인
- **Pass Gate**: 3개 엔진에서 로봇을 `q_sh = -0.62`로 스폰해 1초간 고정 PD 유지 시 `base_z`가 `0.269 ± 0.002 m`로 일치하고 4-bar 링크 이탈 없음.

### Phase 1. 3개 엔진 오픈루프 물리 패리티 검증 (학습 전 필수!)
- **목적**: "시뮬레이터 물리 세팅이 정말 똑같은가?"를 RL 학습 돌리기 전에 숫자로 먼저 증명한다.
- **작업**:
  1. 공통 검증 스크립트 `verify_physics_parity.py` 작성 (각 엔진 venv에서 동일 입력 실행 후 CSV 저장):
     - **테스트 A (공중 자유낙하/스윙)**: 숄더 `armature=0.040, frictionloss=2.0, damping=0.45, kp=81.5, kd=1.12, Back-EMF=1.65, delay=5ms` 설정 후 스텝 입력 `q_target: -0.62 → -0.20 → -0.62`
     - **테스트 B (실기 로그 오픈루프 리플레이)**: `run_20261215_144731_full.csv`의 1회 점프 구간(`target_l/r`, `speed_l/r`)을 3개 엔진 + `sim2sim` `identified`에 동일 입력
     - **테스트 C (바퀴 속도 응답)**: 공중 및 접지 상태에서 바퀴 속도 명령 `0 → +5 → 0 rad/s` (`wheel_kd=0.84, fric=0.15, damp=0.042`)
  2. **⚠️ 엔진별 물리 API 주의점 체크**:
     - **PhysX**: `joint_friction`은 동마찰/정마찰 모델이 MuJoCo `frictionloss`와 다를 수 있으므로, `joint_friction` vs 액추에이터 내부 Coulomb 마찰 토크(`-fric * tanh(qd / 0.1)`) 중 실기 응답과 더 잘 일치하는 쪽 확인 및 문서화. `armature`는 `write_joint_armature_to_sim`으로 적용.
     - **Newton (`Kamino`)**: `mjc:frictionloss` / `armature` / `damping`이 `KaminoSolverCfg`에서 정확히 반영되는지 테스트 A로 직접 검증.
- **Pass Gate**: 3개 엔진 간 오픈루프 스텝 응답 `q_RMSE < 0.03 rad`, `qd_RMSE < 0.8 rad/s`, `tau_RMSE < 2.0 Nm` 이내 일치 (차이가 남으면 그 차이를 리포트에 정량 기록).

### Phase 2. `mjlab` 기준선 (`flat_s3`) 구현 & 학습
- **작업**:
  1. `mj_lab/robots/flamingo_light/stairs/stair_cfg.py` (또는 신규 `flat_chn4_cfg.py`)에 **`FlamingoFlatEnvCfg` + CHN4 풀 SysID DR (`armature 0.018..0.052`, `fric 0.3..3.5`, `damp 0.10..0.80`, `4-Q Back-EMF 0.80..2.20`, `wheel_kd 0.84 × (0.83..1.65)`, `delay 0..3 substeps`, `mass +2.5..+4.8 kg`, `flamingo_light_v73.xml`)**을 적용한 `mjlab:flamingo_v73_chn4_flat` 태스크 추가.
  2. 확정된 `SAC++`로 동일 프레임 예산 × `3 seeds (42, 43, 44)` 학습 + W&B 로깅 (`--use_wandb`). 실제 환경 transition 수를 기록해 비교한다.
  3. 학습 중 wall-clock 시간, `steps/sec (FPS)`, VRAM 사용량, `eval_return` 커브 기록.
  4. 체크포인트 ONNX export (`69 → 4`, obs normalizer fused).
- **Pass Gate**: `sim2sim --physics identified` (`5 ms`)에서 정지 `drift < 3 cm, wv < 0.35, wy < 0.05`, 4종 브레이킹(`-0.30, +0.10, +0.15, +0.50 → 0`) & 요(`±0.8`) 전부 통과.

### Phase 3. `IsaacLab` (PhysX) 1:1 동일 환경 이식 & 학습
- **작업**:
  1. `/home/cocel/Desktop/bjy/cocelo-rl-isaaclab` (또는 `/home/cocel/IsaacLab3`의 `isaaclab_physx` 백엔드)에 `FlamingoChn4FlatPhysXEnvCfg` 신규 작성 (기존 `cocelo-rl-isaaclab`의 `flamingo_light_env` 코드 구조 참고, 단 보상/관측/행동/DR은 **Section 1 스펙 100% 그대로** 구현).
  2. 커스텀 액추에이터 `Chn4PacketPdActuator` 구현 (`PacketPd` + 4-Q Back-EMF + `0~15 ms` 지연 + `BrakedShoulderAction`).
  3. 커스텀 `FlatBrakeVelocityCommand` + `wheel_position_error` / `heading_error` / `sensor_bias` (에피소드 고정 `gravity_bias / angular_bias / joint_bias / gyro_bias / radius_scale`) 1:1 이식.
  4. **관측/보상 단위 테스트**: 랜덤 상태 1개에서 `mjlab`과 `IsaacLab-PhysX`의 69-dim Actor 관측 벡터 및 27개 개별 보상 항 값이 `1e-3` 이내 일치하는지 unit test 통과 후 학습 시작!
  5. Phase 2와 **완전히 동일한 RL 알고리즘·하이퍼파라미터·프레임 예산·3 seeds (`42, 43, 44`)**로 학습 + ONNX export (동일 `69 → 4` 입출력 규격 검증).
- **Pass Gate**: 관측/보상 패리티 테스트 통과 + 3 seeds 학습 완료 + ONNX export 후 `sim2sim` 로드 성공.

### Phase 4. `IsaacLab 3.0` (Newton) 1:1 동일 환경 이식 & 학습
- **추가 물리 검증 (2026-12-15)**: 질량·관성·CoM 및 64개 독립 world의 기계 파라미터 응답, 지면 마찰 응답, PacketPd의 12개 계수/토크/지연 시험을 검증했다. Flamingo 전체 모델의 USD→Newton→Kamino 값을 점검하고 관절 마찰·감쇠를 native 적용으로 전환, 캐스터 armature/damping을 각각 0.001로 수정했다. [물리 검증 기록](docs/benchmark_3sim/newton_physics_audit.md). 64-world fixture와 실제 64-Flamingo DR 환경 구현은 구분할 것.
- **지원 검증 완료 (2026-12-15)**: 설치된 Kamino에서 armature·native damping·Coulomb friction의 7개 해석해 응답 시험 및 armature `0.040→0.052` 런타임 변경 시험 통과. IsaacLab3 Flamingo의 실제 native model에 숄더 `0.040` / 바퀴 `0.010` 적용 확인. [근거와 재현 명령](docs/benchmark_3sim/kamino_dynamics_support.md). 이전 정책 전이 결과는 Newton armature=0 실행이므로 수정 설정으로 재평가해야 한다.
- **작업**:
  1. `/home/cocel/IsaacLab3`에서 Phase 3와 동일한 태스크 구조를 `isaaclab_newton` 백엔드(`KaminoSolverCfg` 1순위; 만약 Kamino에서 4-bar 또는 contact sensor 호환 이슈 발생 시 즉시 원인을 기록하고 `MJWarpSolverCfg` 및/또는 해결 패치 적용)로 구성.
  2. Phase 1에서 검증된 물리 파라미터 매핑(`armature`, `frictionloss`, `damping`, mass/inertia DR, `geom_friction`)이 GPU per-env로 실제 적용되는지 스모크 테스트로 확인 (env별 분산 print 필수!).
  3. Phase 3와 동일한 관측/보상 1:1 패리티 테스트 통과 후, **동일한 RL 알고리즘·하이퍼파라미터·프레임 예산·3 seeds (`42, 43, 44`)**로 학습 + ONNX export.
- **Pass Gate**: GPU per-env DR 적용 검증 + 3 seeds 학습 완료 + ONNX export 후 `sim2sim` 로드 성공.

### Phase 5. 통합 평가 & 최종 비교 리포트 작성
- **단일 공정 평가 스위트** (`eval_3sim_benchmark.py` — 모든 엔진의 ONNX 정책을 **제3의 공통 평가기인 CPU MuJoCo `sim2sim` + 3개 엔진 크로스 평가**에 투입):
  1. **학습 효율 비교**:
     - Wall-clock time (분), 총 FPS (`env_steps / sec`), GPU 메모리 (GB), 수렴 속도 (목표 보상 도달 프레임 수)
  2. **공통 `sim2sim` 평가 (`identified` 5 ms / `identified` 15 ms / `nominal` 10 ms / 가혹 DR 10종)**:
     - 제자리 정지 (`10 s`): `planar_drift_cm`, `wheel_vel_std`, `pitch_rate_std`, `max_tilt_deg`, `q_min`
     - 속도 추종 (`vx = -0.4, +0.2, +0.5 m/s`, `wz = ±0.8 rad/s`): `vx_rmse`, `wz_rmse`, `caster_contact_frac`
     - 브레이킹 (`-0.30, +0.10, +0.15, +0.50 → 0`): 생존 여부, 정지 후 `wv_std`, 최대 기울기
     - 외란 복원 (`0.35 m/s` 수평 push): 복원 시간, 생존율
  3. **Cross-Simulator Transfer Matrix (3×3 행렬)**:
     - 행 = 학습 엔진 (`mjlab`, `PhysX`, `Newton`), 열 = 평가 엔진 (`mjlab`, `PhysX`, `Newton`, `CPU MuJoCo identified`) → 어느 엔진에서 학습한 정책이 타 엔진/실기 모델로 가장 잘 전이되는지 한눈에 비교.
  4. **실기 CHN4 안전 배포 검증 (선택 — 사용자 승인 시)**:
     - 3개 엔진 1위 ONNX의 `sha256` YAML 생성 (`sim2real/flamingo_light/configs/bench_{mjlab,physx,newton}.yaml`) → 동일 배터리/바닥 조건에서 실기 30초 정지·저속 주행·브레이킹 로그 수집 후 `wv_std / wy_std / drift` 실측 비교.
- **최종 산출물**: `benchmark_3sim_report.md` (비교표 + 학습곡선/응답 플롯 PNG + 3×3 전이 행렬 + 엔진별 장단점 결론).

---

## 3. 사전에 피해야 할 실전 함정 (Known Gotchas)

1. **`mjlab` GPU Mass/Inertia DR 무효화 함정**: `dr.body_mass`나 일반 이벤트 함수는 `mjlab` GPU Warp에서 per-env 모델 필드를 자동 확장하지 않음. 반드시 `@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)` 데코레이터가 붙은 `randomize_mass_and_inertia_v9`를 사용할 것 (스모크 테스트에서 `body_mass.min() != body_mass.max()` 직접 출력 검증 필수!).
2. **`IsaacLab` / `Newton` per-env DR 확인**: `startup` vs `reset` 모드에서 실제 시뮬레이터 내부 버퍼(`dof_armature`, `dof_frictionloss`, `body_mass`)가 env마다 다르게 들어갔는지 반드시 64-env 스모크 테스트로 `min / max / mean`을 찍어 검증할 것.
3. **4-Quadrant Back-EMF 부호 함정**: 속도와 토크가 **같은 부호(`tau * qd > 0`, 모터링)**일 때만 `35 - slope*|qd|`로 제한하고, **반대 부호(`tau * qd < 0`, 제동/착지)**에서는 `35 Nm` 풀토크를 허용해야 실기(`RMSE 1.2 Nm`)와 일치한다. 단순 대칭 클램프 `|tau| <= 35 - slope*|qd|`는 제동 토크를 과소평가함.
4. **로봇 에셋 버전 혼용 금지**: `cocelo-rl-isaaclab`의 `v03_0_2`와 `wheeled_bipedal_rl`의 `v01_2_2 / v73`은 질량·메쉬가 다르다. 반드시 Phase 0에서 하나의 에셋으로 통일.
5. **ONNX 입출력 정규화 일치**: `mjlab` SAC++ ONNX는 obs normalizer가 그래프 안에 **fused** 돼 있으며, `sdk` / `sim2sim`의 `RampedPolicy`는 정규화되지 않은 raw 69-dim obs를 그대로 ONNX에 넣는다. `IsaacLab` / `IsaacLab 3.0` (`RSL-RL` 또는 `SAC++`)에서도 반드시 obs normalizer를 ONNX 내부에 fuse해 내보내고, `onnxruntime` CPU에서 `PyTorch vs ONNX` 출력 오차 `< 1e-5`를 검증할 것.
6. **`brake_shoulder_target` import 경로**: `wheeled_bipedal_rl` 런타임 레포는 `sdk.flamingo_light.f4_light_sdk.extensions.shoulder_guard`, 워크트리 `cory`는 `sim2real.ws_jy_v73.shoulder_guard`에 위치함 (`try/except` 양쪽 호환 유지).
7. **실기 지연 기준**: 기존 `15~20 ms`는 과대추정이었고, 19회 점프 첫 20ms 스텝 응답 실측 결과 실제 지연은 **`~3~5 ms` (`1 substep`)** (SDK 루프 `1.47 ms`). `identified.yaml`은 이미 `delay_ms: 5`로 교정 완료됨. 학습 DR은 **`0~15 ms` (`0~3 substeps`)** 유지.
8. **IsaacLab `auto_reset` terminal obs 이슈 (`SAC++` 확정)**: `mj_lab/sacpp/sacpp/envs/isaaclab.py`가 reset obs를 replay의 next obs로 쓰는 것을 코드에서 확인했다. 환경의 reset 직전 Actor/Critic 관측 캡처 및 wrapper/replay 연결을 구현하고, termination/timeout bootstrap 테스트를 통과한 뒤 학습한다. PPO로 자동 전환하지 않는다.

---

## 4. 다음 에이전트 착수 시 첫 3단계 체크리스트

- [x] 공통 RL 알고리즘: **SAC++ 우선 진행** (2026-12-15 사용자 확정)
- [ ] Newton 솔버 구성: `Kamino` 우선 + `MJWarp` 보조 여부 미확정
- [ ] SAC++ IsaacLab terminal Actor/Critic obs 캡처 및 replay/timeout 처리 검증
- [ ] Phase 0 실행: `flamingo_light_v73.xml` → `flamingo_light_v73.usd` 변환 및 3개 엔진 스폰/4-bar 패리티 확인
- [ ] Phase 1 실행: 오픈루프 스텝 응답 + 실기 로그 리플레이 3개 엔진 패리티 검증 통과 후 Phase 2~5 순차 진행
