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

## 플라밍고 라이트 캐스터 계단 학습

`mjlab:flamingo_caster_step`은 8kg 플라밍고 라이트로 높이 5~20cm의 단일 단차를 오르는 SAC++ 태스크입니다. 캐스터 지지, 스윙 바퀴 하중 제거와 들어올리기, 구동륜 순차 안착을 보상합니다.

위 환경 설치 후 저장소 루트에서 SAC++를 추가로 설치합니다. 로봇 모델은 기존 Flamingo 시뮬레이션 번들에서 `assets/flamingo_light_v01_2_2/` 디렉토리를 가져옵니다. 다른 위치에 보관했다면 해당 모델 디렉토리를 `FLAMINGO_ASSET_DIR`로 지정합니다. 모델 디렉토리 안에는 `assets/xml/`과 `assets/mesh/`가 있어야 합니다.

```bash
uv pip install -e mj_lab/sacpp
export FLAMINGO_ASSET_DIR=/path/to/flamingo_light_v01_2_2
export MUJOCO_GL=egl

python -m mj_lab.scripts.flamingo_caster.smoke

# 기존 8kg SAC++ 정책에서 actor와 관측 정규화만 이어받아 학습합니다.
bash mj_lab/scripts/flamingo_caster/run_high_riser.sh \
  /path/to/prior_8kg_checkpoint.pt logs/flamingo_high_riser
```

학습은 384개 환경에서 8,000 벡터 스텝 동안 실행되며, 출력 디렉토리에 체크포인트와 고정 높이 평가 CSV를 저장합니다. GPU가 연결된 Colab에서도 모델과 초기 체크포인트 경로를 지정해 같은 스크립트를 실행할 수 있습니다.

```bash
python -m mj_lab.scripts.flamingo_caster.evaluate_heights \
  /path/to/final.pt logs/flamingo_high_riser/evaluation.csv

# 영상 렌더링에는 FFmpeg가 필요합니다. 높이를 생략하면 7개를 모두 렌더링합니다.
python -m mj_lab.scripts.flamingo_caster.render_rollouts \
  /path/to/final.pt logs/flamingo_high_riser/videos 10 17.5 20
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
