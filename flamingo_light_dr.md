# Flamingo Light (CHN4) Domain Randomization 정리

실기 CHN4 로그(`run_20261215_012830_full.csv` 바퀴 동정 + `run_20261215_144731_full.csv` 19회 점프 동정)를 기반으로 현재 학습 환경에 적용된 전체 Domain Randomization(DR) 설정입니다.

- **계단 학습 (현재 진행 중, `v73_chn4_stairs_v2`)**: `mj_lab/robots/flamingo_light/stairs/v73_chn4_stairs_cfg.py`
- **점프 학습 (확정본 `jump_v6_27k`)**: `mj_lab/robots/flamingo_light/stairs/jump_cfg.py`
- **공통 액추에이터 / 질량 DR**: `mj_lab/robots/flamingo_light/stairs/stair_cfg.py`
- **센서 바이어스 / 관측 노이즈**: `mj_lab/robots/flamingo_light/common/mdp.py`, `mj_lab/robots/flamingo_light/backups/flat_env_cfg.py`
- **`sim2sim` 실기 프로파일**: `sim2sim/flamingo_light/configs/identified.yaml`

---

## 1. 액추에이터 & 통신 지연 DR (`mode="reset"`, 매 에피소드 리셋 시 샘플링)

실기 펌웨어 토크 윈도우(`PacketPd`: `fw_kp=90, fw_kd=1.5, fw_effort=36 Nm` / 바퀴 `fw_kd=1.5, fw_effort=17 Nm`) + **4-Quadrant BLDC Back-EMF** (`tau * qd > 0` 구동 시 `tau_max = max(0, effort - slope * |qd|)`, 제동 시 `35 Nm` 풀토크) 위에서 샘플링됩니다.

| 항목 | 기준값 (CHN4 실측 / `identified.yaml`) | 학습 DR 범위 | 분포 | 비고 |
|---|---:|---|---|---|
| 숄더 `kp` | `81.5 Nm/rad` | `×(0.92, 1.15)` → **`75.0 ~ 93.7 Nm/rad`** | Log-uniform | 펌웨어 설정 90 대비 실효 게인 |
| 숄더 `kd` | `1.12 Nm·s/rad` | `×(0.85, 1.38)` → **`0.95 ~ 1.55 Nm·s/rad`** | Log-uniform | 펌웨어 설정 1.5 대비 실효 감쇠 |
| 숄더 `effort` (stall) | `35.0 Nm` | 고정 `35.0 Nm` | 고정 | 펌웨어 36 Nm, 고속에서 Back-EMF로 감소 |
| 숄더 4-Q Back-EMF `slope` | `1.65 Nm/(rad/s)` | **`0.80 ~ 2.20 Nm/(rad/s)`** | Uniform | `7 rad/s` 기준 구동 토크 `~23.5 Nm` |
| 바퀴 `kd` | `0.84 Nm·s/rad` | `×(0.83, 1.65)` → **`0.70 ~ 1.39 Nm·s/rad`** | Log-uniform | 실기 동정 L=0.81 / R=0.86 |
| 바퀴 `effort` | `17.0 Nm` | 고정 `17.0 Nm` | 고정 | - |
| 제어 파이프라인 지연 (`delay`) — **계단 `v2`** | **`5 ms` (`1 substep`)** | **`0 ~ 3 substeps` (`0 ~ 15 ms`)** | Discrete uniform | 19회 점프 첫 20ms 스텝응답 실측 `~3~5 ms`, SDK 루프 `1.5 ms` |
| 제어 파이프라인 지연 (`delay`) — **점프 `v6`** | `15 ms` (`3 substeps`) | `2 ~ 5 substeps` (`10 ~ 25 ms`) | Discrete uniform | `jump_v6_27k`는 `0~15 ms` 전 구간 검증 완료 |

---

## 2. 관절 관성 & 기계 마찰/댐핑 DR (`mode="startup"`, 환경별 고정)

실기 19회 점프 공중 자유낙하 구간(`R²=0.90~0.92`)과 4-사분면 토크 피팅으로 측정한 기어박스 반사관성·마찰·점성저항입니다.

| 항목 | 기준값 (CHN4 실측 / `identified.yaml`) | 학습 DR 범위 | 단위 | 비고 |
|---|---:|---|---|---|
| 숄더 `armature` (반사관성) | `0.040` | **`0.018 ~ 0.052`** | `kg·m²` | 기존 URDF(`0.01`) 대비 실기 4배 |
| 숄더 `frictionloss` (건마찰) | `2.0` | **`0.3 ~ 3.5`** | `Nm` | 냉간~발열 마찰 증가(열 드리프트) 포함 |
| 숄더 `damping` (점성저항) | `0.45` | **`0.10 ~ 0.80`** | `Nm·s/rad` | - |
| 바퀴 `frictionloss` | `0.15` | **`0.00 ~ 0.28`** | `Nm` | `012830` 로그 동정 |
| 바퀴 `damping` | `0.042` | **`0.00 ~ 0.08`** | `Nm·s/rad` | `012830` 로그 동정 |

---

## 3. 질량, 관성모멘트, 무게중심(CoM) & 지면 마찰 DR (`mode="startup"`)

`randomize_mass_and_inertia_v9` (`@requires_model_fields("body_mass", "body_inertia")` 적용 — GPU per-env 확장 검증 완료).

| 항목 | 기준값 (CHN4 실측 / `play`) | 학습 DR 범위 | 비고 |
|---|---:|---|---|
| `base_link` 추가 질량 | `+3.5 kg` (총 **`8.73 kg`**) | **`+2.5 ~ +4.8 kg`** (총 **`7.7 ~ 10.0 kg`**) | 기본 URDF 질량 `5.23 kg` 보정 |
| 기타 링크 질량 스케일 | `×1.00` | **`×(0.88, 1.12)`** | 다리/바퀴 링크 질량 변동 |
| 바디 관성모멘트 스케일 | `×1.00` | **`×(0.88, 1.12) × (m_new / m_def)`** | 질량 변화와 물리적으로 일관되게 스케일 |
| `base_link` CoM 오프셋 (`body_ipos`) | `0.0 m` | **`[-0.02, +0.02] m`** (`x, y, z`) | 배터리/장비 편심 대응 |
| 지면 접촉 마찰 (`geom_friction`) | `0.90` | 계단: **`0.45 ~ 1.30`** / 평지·점프: **`0.40 ~ 1.30`** | 미끄러운 타일~고무 바닥 |

---

## 4. 초기 상태 & 외란(Push) DR

| 항목 | 계단 env (`75%`) | 평지 env (`25%`) / 점프 env |
|---|---|---|
| 초기 위치 `x, y, z` | `x: ±0.20 m`, `y: ±0.25 m`, `z: 0~0.015 m` | `x, y: ±0.50 m` |
| 초기 `yaw` | `±0.08 rad` (`±4.6°`) | `[-π, +π]` |
| 초기 선/각속도 | `0.0` | 평지 `±0.30` / 점프 `±0.20` |
| 초기 숄더 관절 오프셋 (`reset_joints`) | **`[-0.05, +0.06] rad`** | **`[-0.06, +0.08] rad`** |
| 외부 속도 외란 (`push_robot`) | 없음 | 매 **`10 ~ 15 s`**, `vx, vy ∈ [-0.35, +0.35] m/s` |

---

## 5. 관측 노이즈 & 센서 바이어스 DR (69-dim Blind Actor 전용, Critic은 노이즈 없음)

### 5-1. 매 스텝 균일 노이즈 (`observations()`)
| 관측 항목 | 스케일 | 매 스텝 노이즈 (`Uniform`) |
|---|---:|---|
| `base_ang_vel` | `0.25` | **`±0.20 rad/s`** |
| `projected_gravity` | `1.0` | **`±0.05`** |
| `joint_pos` | `1.0` | **`±0.01 rad`** |
| `joint_vel` | `0.05` | **`±1.5 rad/s`** |
| `wheel_position_error` | `5.0` | **`±0.005 m`** |
| `heading_error` | `2.0` | **`±0.003 rad`** |
| `velocity_commands`, `actions` | - | `0` |

### 5-2. 에피소드 고정 센서 바이어스 (`sensor_bias=True`, `common/mdp.py`)
| 바이어스 항목 | 범위 | 의미 |
|---|---|---|
| `gravity_bias` | **`±0.05`** | IMU 설치 오차 / 기울기 바이어스 (`~±2.9°`) |
| `angular_bias` | **`±0.05 rad/s`** | IMU 자이로 영점 오차 |
| `joint_bias` | **`±0.02 rad`** | 관절 엔코더 영점 오차 (`~±1.15°`) |
| `gyro_bias` (헤딩 적분) | **`±0.0014 rad/s`** | 정지 중 요 드리프트 |
| `radius_scale` (바퀴 오도메트리) | **`×(0.97, 1.03)`** | 바퀴 유효 반경 `±3%` 오차 |

---

## 6. 지형 & 커맨드 샘플링 범위

| 항목 | `v73_chn4_stairs_v2` (계단 75% + 평지 25%) | `jump_v6` (평지 + 버튼 점프) |
|---|---|---|
| 계단 커리큘럼 | 8레벨 **`4 ~ 18 cm`** (`2 cm` 간격), 10단, 디딤판 **`0.28 ~ 0.38 m`**, 챌린지 `1/8` (`14~18 cm`) | 평지 (`plane`) |
| 계단 커맨드 (`75%`) | `climb_vx ∈ [0.40, 0.55]`, `wz ∈ [-0.35, 0.35]`, 정지 `10%`, 직진 `88%` | - |
| 평지/브레이킹 커맨드 (`25%`) | `vx ∈ [-0.55, 0.60]`, `wz ∈ [-1.20, 1.20]`, 정지 `25%`, 직진 `20%`, 저속(`[0.06, 0.22]`) `28%`, 리샘플 `4~7 s` | 순수 평지 `25%`, 제자리 점프 `42%`, 주행 점프(`vx 0.15~0.55`) `33%`, 점프 펄스 **`0.36 ~ 0.48 s`** |
| 로봇 XML | `flamingo_light_v73.xml` (앞 코 제거, `sim2sim` 기본값과 동일) | `flamingo_light_v01_2_2.xml` (앞 코 포함) |
| 하드웨어 안전 리밋 | 숄더 `[-0.77, +0.07] rad` (`BrakedShoulderAction` + substep `shoulder_trip`), 기울기 소프트 `28.6°` / 즉사 평지 `34.4°`·계단 `49.5°` | 동일 (즉사 `34.4°`) |
