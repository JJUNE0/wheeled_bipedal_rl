# FlaminGO Light v7.3 FlatFix (40k) 실기 배포 패키지

로봇 `UVSX`의 `/home/cocelo/ws_jy_v73`에 압축을 풀어 바로 실행합니다. 기존 `f4_light_sdk 0.1.4`, `f4-light-core 0.1.9-1`, `~/ws/flamingo_deploy/bin/mcu_sniff` 권한을 그대로 사용합니다.

## v7.2b 대비 핵심 변경점 (`v73_flatfix_40k`)
- **실기 `PacketPd` + `BrakedShoulderAction` 100% 매칭**:
  - `f4-light-core`에 전송하는 게인 `kp = [90, 90, 0, 0]`, `kd = [1.5, 1.5, 1.5, 1.5]`와 패킷 도착 시 토크 윈도우(`limitAction`: 어깨 `±36 Nm`, 바퀴 `±17 Nm`), 그리고 그때의 실측 기계 응답(`kp_eff = 86.3`, `kd_eff = 1.2`, 바퀴 `kd_eff = 0.92`, 지연 `15~30 ms`)을 그대로 모델링해 학습했습니다.
  - 어깨 한계(`[-0.77, +0.07] rad`) 접근 시 속도와 `20 ms` 지연을 예측해 부드럽게 감속하는 `shoulder_predictive_braking: true` (`shoulder_guard.py`)가 활성화되어 하드스톱 E-stop을 방지합니다.
- **평지 2륜 직립 주행 + 18 cm 계단 등반 통합 (`35%` 평지 + `65%` 계단 `12~19 cm`)**:
  - **정지(`vx = 0, wz = 0`)**: 캐스터에 안정적으로 착지(`q ≈ -0.02 rad`)해 전력 소모와 진동 없이 대기합니다.
  - **평지 전·후진 / 조향 / 제자리 회전**: 명령이 들어오면 즉시 두 바퀴로 일어서서(`q ≈ -0.64 rad`) 캐스터 끌림 없이 전진(`0..+0.55 m/s`), 후진(`0..-0.40 m/s`), 좌·우 곡선 주행 및 회전(`-0.60..+0.60 rad/s`, `yaw_ramp = 2.0 rad/s²`)을 수행합니다.
  - **계단 등반**: 계단 앞에서 전진(`0.45~0.55 m/s`)하면 턱을 감지해 두 발 동시 버니합으로 `18 cm` 계단까지 등반합니다.
- **백업 계단 전용 설정 포함**: 낮은 자세로 접근하는 순수 계단 정책(`v73_s3_100k`)도 `configs/flamingo_light_v73_stairs_100k.yaml`로 함께 포함되어 필요 시 `--config`로 즉시 전환할 수 있습니다.

## 1. 오프라인 & 패시브 점검 (모터 미구동)

```sh
cd ~/ws_jy_v73
python3 run_policy.py check
python3 run_policy.py check --passive
```

`check`는 ONNX 해시(`69 → 4`)와 `Sim2Sim` 기준 60프레임 관측(`state`)·추론(`action`)·예측 제동 타깃(`targets`)·펌웨어 패킷 토크(`torque`) 패리티를 오프라인으로 검증합니다. `check --passive`는 `/etc/f4_light_core/yaml/robot.yaml` 한계와 `mcu_sniff` 바퀴 엔코더 수신만 확인하며 모터에는 아무 명령도 보내지 않습니다.

## 2. 조이스틱 매핑 점검 (모터 미구동)

```sh
python3 run_policy.py joy
```

- **왼쪽 스틱 위/아래 (`left_y`)**: 전진 `+0.55 m/s` / 후진 `-0.40 m/s`
- **왼쪽 스틱 좌/우 (`left_x`)**: 좌회전 `+0.60 rad/s` / 우회전 `-0.60 rad/s`

## 3. 실기 주행 절차 (정지 전환 → 평지 저속/회전 → 일반 주행 및 계단)

1. 평지에서 **LT**를 길게 눌러 기본 `FLAT_DRIVE`로 로봇을 세운 뒤 LT·RT와 스틱을 중립으로 놓습니다.
2. 아래 명령을 실행하고 **L3+R3**(양쪽 스틱을 수직으로 딸깍 소리 나게 동시에 **3초** 누름)로 제어권을 넘깁니다.
3. 첫 `1.2초`(`startup_zero_s`) 동안은 자동으로 `(0, 0)` 명령이 인가되어 낮게 앉아 안정화한 뒤 조이스틱 입력을 받습니다.
4. **운용 중 전환 / 종료 / 비상정지**:
   - **LT 3초 유지**: 코어 내장 `FLAT_DRIVE`로 복귀 (다시 **L3+R3 3초** 누르면 `v7.3` 정책 재진입)
   - **RT 3초 유지** 또는 **Ctrl+C 1회**: 코어 `SIT` 정책으로 안전하게 착지 후 종료
   - **LT+RT 동시 입력** 또는 **물리 E-stop**: 즉시 비상정지 (코어 하드웨어 E-stop 그대로 동작)

```sh
# 1단계: 정지 전환 및 착지 자세 확인 (5초 후 자동 SIT 종료)
python3 run_policy.py run --input fixed --vx 0 --duration 5

# 2단계: 평지 저속 전·후진 및 좌·우 조향 확인 (속도/회전 제한)
python3 run_policy.py run --max-vx 0.30 --max-wz 0.35

# 3단계: 일반 평지 주행 및 계단 등반 (전진 최대 0.55 m/s, 후진 -0.40 m/s, 조향 ±0.60 rad/s)
python3 run_policy.py run

# (선택) 백업 순수 계단 정책(v7.3 Stage 3 100k) 실행 시
python3 run_policy.py --config configs/flamingo_light_v73_stairs_100k.yaml run
```
