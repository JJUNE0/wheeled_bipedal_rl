# Wheeled Bipedal RL (TITA mjlab + Sim2Sim)

TITA 이륜 이족 로봇용 **mjlab (MuJoCo Warp) + FlashSAC** 학습 코드와 **MuJoCo Sim2Sim** 검증 코드 패키지입니다.

## 디렉토리 구조

```text
wheeled_bipedal_rl/
├── mj_lab/
│   ├── flash_sac/                   # FlashSAC 어댑터(env.py), 러너 설정, runtime, export, vendor(flash_rl)
│   ├── checkpoint.py                # 학습/재생 체크포인트 저장 계약
│   ├── robots/tita/
│   │   ├── common/                  # TITA 로봇 모델(robot_cfg.py), 공통 MDP
│   │   ├── flat_env_cfg.py          # 기본 평지 주행 환경
│   │   ├── roll_pitch_height/       # RPH (Roll / Pitch / Height) 정지·자세 제어 환경
│   │   ├── residual/                # 평지(RPH) Frozen Base + Torque Residual 환경
│   │   └── stairs/                  # 계단 오르기 (stairs, stairs_blind, stairs_blind_pose, stairs_rph_mix)
│   └── scripts/
│       ├── train.py                 # Base 정책 학습 (flat, flat_roll_pitch_height, stairs*)
│       ├── play.py                  # mjlab 체크포인트 재생 및 비디오 렌더링
│       ├── train_residual_torque.py # 평지 정지 Torque Residual 학습
│       ├── train_residual_mixed_commands.py
│       ├── train_residual_mixed_finetune.py
│       └── train_residual_mixed500.py
└── sim2sim/
    ├── checkpoint_store.py          # 로컬 체크포인트 레지스트리
    ├── config/policies.json         # 기본 Base / Residual 체크포인트 경로 설정
    ├── robot/tita/                  # TITA URDF / meshes / MuJoCo XML
    └── sim2sim_ros2_jazzy/          # MuJoCo Sim2Sim 런처 및 ROS 2 노드
```

## 환경 설치

Python 3.12 가상환경에서 `mjlab==1.6.0`과 본 패키지를 editable 설치합니다.

```bash
uv venv --python /usr/bin/python3.12 ~/venvs/mjlab
uv pip install --python ~/venvs/mjlab/bin/python \
  'mjlab==1.6.0' -e mj_lab 'torch==2.9.1' --torch-backend=cu128
source ~/venvs/mjlab/bin/activate
```

## 학습 실행 예시

### 1) RPH (Roll / Pitch / Height) Base 학습 (기본 100k)
```bash
python -m mj_lab.scripts.train \
  --task flat_roll_pitch_height \
  --num_envs 1024 \
  --steps 100000
```

### 2) 계단 오르기 Base 학습 (기본 200k)
```bash
# Blind pose stair ascent
python -m mj_lab.scripts.train \
  --task stairs_blind_pose \
  --num_envs 1024 \
  --steps 200000

# Stairs + RPH 혼합 학습
python -m mj_lab.scripts.train \
  --task stairs_rph_mix \
  --rph-fraction 0.1 \
  --num_envs 1024 \
  --steps 200000
```

### 3) 평지(RPH) Torque Residual 학습 (기본 50k)
```bash
# 정지(Stationary) Torque Residual (LPF60)
python -m mj_lab.scripts.train_residual_torque \
  --teacher <path/to/rph_base/model_100000> \
  --reference-config <path/to/rph_base/model_100000/ddt.json> \
  --output logs/residual_rph_50k \
  --steps 50000

# 정지 + 주행 혼합 500Hz Torque Residual
python -m mj_lab.scripts.train_residual_mixed500 \
  --teacher <path/to/rph_base/model_100000> \
  --reference-config <path/to/rph_base/model_100000/ddt.json> \
  --output logs/residual_mixed500_50k \
  --steps 50000
```

## Sim2Sim 실행 예시

기본 대표 체크포인트가 `sim2sim/checkpoints/`에 포함되어 있으며, `sim2sim/config/policies.json`과 `sim2sim/config/stairs_base.json`에 연결되어 있습니다.

- `sim2sim/checkpoints/rph_base/` — RPH Base (80k)
- `sim2sim/checkpoints/rph_residual_torque/` — 평지(RPH) Torque Residual (88k, 500Hz / LPF60)
- `sim2sim/checkpoints/stairs_base/` — 계단 오르기 Base (`stairs_rph_mix`, 85k)

```bash
# RPH Base 단독 Sim2Sim (policies.json 기본값 사용)
python sim2sim/sim2sim_ros2_jazzy/launch/sim2sim.launch.py

# RPH Base + Torque Residual Sim2Sim (policies.json 기본값 사용)
python sim2sim/sim2sim_ros2_jazzy/launch/sim2sim.residual.torque.launch.py

# 계단 오르기 Base Sim2Sim
python sim2sim/sim2sim_ros2_jazzy/launch/sim2sim.launch.py \
  --config sim2sim/config/stairs_base.json
```
