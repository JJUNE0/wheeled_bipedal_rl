"""Physics adapters. Learning and task tensors live outside these adapters."""

import json
import math
import re
from pathlib import Path

import numpy as np
import torch

ROOT = next(
    p
    for p in Path(__file__).resolve().parents
    if (p / "assets").is_dir() and (p / "lab").is_dir()
)
ASSET = ROOT / "artifacts/benchmark_3sim/flamingo_light_chn4.usda"
POSE = ROOT / "artifacts/benchmark_3sim/policy_pose.json"


def tensor(x):
    return x.torch if hasattr(x, "torch") else x


class Physics:
    def __init__(self, args, device):
        self.kind = args.env_name.split(":")[0]
        self.native = self.kind == "newton"
        self.device = device
        self.n = args.num_envs
        self.args = args
        if not ASSET.is_file():
            raise FileNotFoundError(
                "Run lab/common/benchmark_3sim/prepare_usd.py first"
            )
        self.pose = json.loads(POSE.read_text())
        self.spawn_z = self.pose["base_z"] + 0.005  # 6 mm wheel clearance, like mjlab
        side = math.ceil(math.sqrt(self.n))
        self.origins = torch.tensor(
            [[(i % side) * 3.0, (i // side) * 3.0, 0.0] for i in range(self.n)],
            device=device,
        )
        if self.native:
            self._newton()
        else:
            self._physx()
        self.joint_names = self.robot.joint_names
        self.body_names = self.robot.body_names
        self.act_ids = [
            self.joint_names.index(n)
            for n in (
                "left_shoulder_joint",
                "right_shoulder_joint",
                "left_wheel_joint",
                "right_wheel_joint",
            )
        ]
        self.default_q = tensor(self.robot.data.default_joint_pos).clone()
        self.default_v = torch.zeros_like(self.default_q)
        self.contact_body_names = self.sensor.body_names
        self.friction = torch.tensor([2.0, 2.0, 0.15, 0.15], device=device)
        self.drag = torch.tensor([0.45, 0.45, 0.042, 0.042], device=device)
        if not self.native and args.domain_randomization:
            self.friction = torch.cat(
                (
                    torch.empty(self.n, 2, device=device).uniform_(0.3, 3.5),
                    torch.empty(self.n, 2, device=device).uniform_(0.0, 0.28),
                ),
                1,
            )
            self.drag = torch.cat(
                (
                    torch.empty(self.n, 2, device=device).uniform_(0.1, 0.8),
                    torch.empty(self.n, 2, device=device).uniform_(0.0, 0.08),
                ),
                1,
            )

    def _ground(self, stage):
        from pxr import UsdGeom, UsdPhysics, UsdShade

        ground = UsdGeom.Mesh.Define(stage, "/World/Ground")
        size = max(30.0, math.ceil(math.sqrt(self.n)) * 3.0 + 5)
        ground.CreatePointsAttr(
            [(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)]
        )
        ground.CreateFaceVertexCountsAttr([4])
        ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        material = UsdShade.Material.Define(stage, "/World/Material")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(0.0)
        api.CreateDynamicFrictionAttr(0.0)
        # max(robot_mu, 0) preserves the requested per-env friction distribution
        # with one shared floor, matching mjlab's robot-geom priority rule.
        if not self.native:
            from pxr import PhysxSchema

            PhysxSchema.PhysxMaterialAPI.Apply(
                material.GetPrim()
            ).CreateFrictionCombineModeAttr("max")
        UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(
            material, materialPurpose="physics"
        )

    def _newton(self):
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import IdealPDActuatorCfg
        from isaaclab.app import launch_simulation
        from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
        from isaaclab.cloner.clone_plan import make_clone_plan
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from isaaclab_newton.physics import (
            KaminoMaterialsCfg,
            KaminoPADMMSolverCfg,
            NewtonCfg,
            NewtonShapeCfg,
        )

        cfg = sim_utils.SimulationCfg(
            dt=0.005,
            device=self.device,
            physics=NewtonCfg(
                use_cuda_graph=True,
                default_shape_cfg=NewtonShapeCfg(gap=0.001, mu=0.9),
                solver_cfg=KaminoPADMMSolverCfg(
                    integrator="euler",
                    use_fk_solver=True,
                    max_contacts_per_world=64,
                    materials=KaminoMaterialsCfg(friction_mix_mode="max"),
                ),
            ),
        )
        self.launcher = launch_simulation(cfg, {"device": self.device})
        self.launcher.__enter__()
        self.sim = sim_utils.SimulationContext(cfg)
        self._ground(self.sim.stage)
        sim_utils.create_prim("/World/envs/env_0", "Xform")
        self.robot = Articulation(
            ArticulationCfg(
                prim_path="/World/envs/env_[^/]+/Robot",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(ASSET),
                    activate_contact_sensors=True,
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=False
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0, 0, self.spawn_z),
                    joint_pos={
                        **self.pose["joint_positions"],
                        ".*_wheel_joint": 0.0,
                        ".*_caster_joint": 0.0,
                    },
                ),
                actuators={
                    "motors": IdealPDActuatorCfg(
                        joint_names_expr=[".*_shoulder_joint", ".*_wheel_joint"],
                        stiffness=0.0,
                        damping=0.0,
                        effort_limit_sim=1000.0,
                        velocity_limit_sim=1000.0,
                        armature=None,
                    )
                },
            )
        )
        self.sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/envs/env_[^/]+/Robot/.*",
                update_period=0.005,
                history_length=4,
                track_air_time=True,
                force_threshold=0.0,
            )
        )
        assets = (self.robot.cfg, AssetBaseCfg(prim_path="/World/Ground"))
        shared = (1,)
        if getattr(self.args, "record_camera", False):
            from isaaclab.sensors import Camera, CameraCfg
            from isaaclab_newton.renderers import NewtonWarpRendererCfg
            from pxr import UsdGeom

            # Render-only metre grid makes translation visible in a tracking shot.
            # No CollisionAPI or rigid body is attached to these thin ribbons.
            vertices, indices = [], []
            for line in range(-20, 21):
                for axis in (0, 1):
                    corners = [
                        (-20, line - 0.004),
                        (20, line - 0.004),
                        (20, line + 0.004),
                        (-20, line + 0.004),
                    ]
                    if axis:
                        corners = [(y, x) for x, y in corners]
                    offset = len(vertices)
                    vertices.extend((x, y, 0.0002) for x, y in corners)
                    indices.extend(range(offset, offset + 4))
            grid = UsdGeom.Mesh.Define(self.sim.stage, "/World/RecordingGrid")
            grid.CreatePointsAttr(vertices)
            grid.CreateFaceVertexCountsAttr([4] * (len(vertices) // 4))
            grid.CreateFaceVertexIndicesAttr(indices)
            grid.CreateDisplayColorAttr([(0.28, 0.31, 0.35)])

            self.camera = Camera(
                CameraCfg(
                    prim_path="/World/RecordingCamera",
                    update_period=0.0,
                    height=544,
                    width=960,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=20.0, clipping_range=(0.01, 50.0)
                    ),
                    renderer_cfg=NewtonWarpRendererCfg(enable_shadows=True),
                )
            )
            assets += (self.camera.cfg, AssetBaseCfg(prim_path="/World/RecordingGrid"))
            shared += (2, 3)
        self.sim.set_clone_plan(
            make_clone_plan(
                assets,
                ((0,),),
                self.n,
                shared_assets=shared,
                positions=self.origins.cpu().numpy(),
            )
        )
        self.sim.backend_manager.instantiate_builder_from_stage()
        b = self.sim.backend_manager.builder
        rng = np.random.default_rng(self.args.seed)

        def uniform(lo, hi):
            return float(rng.uniform(lo, hi))

        dr = self.args.domain_randomization
        for i, label in enumerate(b.body_label):
            base = label.endswith("/base_link")
            old = b.body_mass[i]
            mass = (
                old + (uniform(2.5, 4.8) if dr else 3.5)
                if base
                else old * (uniform(0.88, 1.12) if dr else 1.0)
            )
            b.body_mass[i] = mass
            b.body_inertia[i] *= (mass / old) * (uniform(0.88, 1.12) if dr else 1.0)
            if base and dr:
                import warp as wp

                b.body_com[i] = wp.vec3(
                    *(np.asarray(b.body_com[i]) + rng.uniform(-0.02, 0.02, 3))
                )
        env_mu = rng.uniform(0.4, 1.3, self.n) if dr else np.full(self.n, 0.9)
        for i, label in enumerate(b.shape_label):
            m = re.search(r"env_(\d+)", label)
            b.shape_material_mu[i] = float(env_mu[int(m.group(1))]) if m else 0.0
        for j, label in enumerate(b.joint_label):
            i = b.joint_qd_start[j]
            if label.endswith("_shoulder_joint"):
                b.joint_armature[i] = uniform(0.018, 0.052) if dr else 0.04
                b.joint_damping[i] = uniform(0.1, 0.8) if dr else 0.45
                b.joint_friction[i] = uniform(0.3, 3.5) if dr else 2.0
            elif label.endswith("_wheel_joint"):
                b.joint_armature[i] = 0.01
                b.joint_damping[i] = uniform(0, 0.08) if dr else 0.042
                b.joint_friction[i] = uniform(0, 0.28) if dr else 0.15
            elif label.endswith("_caster_joint"):
                b.joint_armature[i] = 0.001
                b.joint_damping[i] = 0.001
        self.sim.reset()
        self.robot.update(0.005)
        model = self.sim.backend_manager.backend.model
        self.physics_stats = {
            name: {
                "min": float(getattr(model, name).numpy().min()),
                "max": float(getattr(model, name).numpy().max()),
                "mean": float(getattr(model, name).numpy().mean()),
            }
            for name in (
                "body_mass",
                "joint_armature",
                "joint_damping",
                "joint_friction",
                "shape_material_mu",
            )
        }
        for group in ("shoulder", "wheel"):
            ids = [
                model.joint_qd_start.numpy()[j]
                for j, n in enumerate(model.joint_label)
                if n.endswith("_" + group + "_joint")
            ]
            for name in ("armature", "damping", "friction"):
                values = getattr(model, "joint_" + name).numpy()[ids]
                self.physics_stats[group + "_" + name] = {
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "mean": float(values.mean()),
                }
        if (
            dr
            and self.physics_stats["shoulder_armature"]["max"]
            - self.physics_stats["shoulder_armature"]["min"]
            < 0.005
        ):
            raise RuntimeError(
                "Per-env shoulder armature DR was overwritten during actuator initialization"
            )
        print("NEWTON PHYSICS", json.dumps(self.physics_stats), flush=True)

    def _physx(self):
        from isaaclab.app import AppLauncher

        self.launcher = AppLauncher(headless=True, device=self.device)
        import isaaclab.sim as sim_utils
        import isaacsim.core.utils.prims as prim_utils
        from isaaclab.actuators import IdealPDActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg
        from isaaclab.sensors import ContactSensor, ContactSensorCfg

        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=0.005, device=self.device)
        )
        self._ground(self.sim.stage)
        for i, pos in enumerate(self.origins.cpu().tolist()):
            prim_utils.create_prim(f"/World/envs/env_{i}", "Xform", translation=pos)
        self.robot = Articulation(
            ArticulationCfg(
                prim_path="/World/envs/env_.*/Robot",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(ASSET),
                    activate_contact_sensors=True,
                    collision_props=sim_utils.CollisionPropertiesCfg(
                        contact_offset=0.001, rest_offset=0.0
                    ),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=32,
                        solver_velocity_iteration_count=8,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    pos=(0, 0, self.spawn_z),
                    joint_pos={
                        **self.pose["joint_positions"],
                        ".*_wheel_joint": 0.0,
                        ".*_caster_joint": 0.0,
                    },
                ),
                actuators={
                    "motors": IdealPDActuatorCfg(
                        joint_names_expr=[".*"],
                        stiffness=0.0,
                        damping=0.0,
                        friction=0.0,
                        effort_limit=1000.0,
                        velocity_limit=1000.0,
                        armature={
                            ".*_shoulder_joint": 0.04,
                            ".*_wheel_joint": 0.01,
                            ".*_caster_joint": 0.001,
                            ".*_leg_joint": 0.0,
                            ".*_upper_joint": 0.0,
                        },
                    )
                },
            )
        )
        self.sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/envs/env_.*/Robot/.*",
                update_period=0.005,
                history_length=4,
                track_air_time=True,
                force_threshold=0.0,
            )
        )
        self.sim.reset()
        self.robot.update(0.005)
        self._physx_materials()

    def _physx_materials(self):
        view = self.robot.root_physx_view
        mass = view.get_masses()
        inertia = view.get_inertias()
        com = view.get_coms()
        base = self.robot.body_names.index("base_link")
        old = mass.clone()
        if self.args.domain_randomization:
            mass *= torch.empty_like(mass).uniform_(0.88, 1.12)
            mass[:, base] = old[:, base] + torch.empty_like(mass[:, base]).uniform_(
                2.5, 4.8
            )
            inertia *= (
                torch.empty_like(mass).uniform_(0.88, 1.12)[:, :, None]
                * (mass / old)[:, :, None]
            )
            com[:, base, :3] += torch.empty_like(com[:, base, :3]).uniform_(-0.02, 0.02)
        else:
            mass[:, base] += 3.5
            inertia *= (mass / old)[:, :, None]
        ids = torch.arange(self.n, device="cpu")
        view.set_masses(mass, ids)
        view.set_inertias(inertia, ids)
        view.set_coms(com, ids)
        material = view.get_material_properties()
        mu = (
            torch.empty((self.n, 1), device=material.device).uniform_(0.4, 1.3)
            if self.args.domain_randomization
            else torch.full((self.n, 1), 0.9, device=material.device)
        )
        material[:, :, 0] = mu
        material[:, :, 1] = mu
        view.set_material_properties(material, ids)
        sh = [
            self.robot.joint_names.index(n + "_shoulder_joint")
            for n in ("left", "right")
        ]
        if self.args.domain_randomization:
            self.robot.write_joint_armature_to_sim(
                torch.empty(self.n, 2, device=self.device).uniform_(0.018, 0.052),
                joint_ids=sh,
            )
        self.physics_stats = {
            "mass_min": float(mass.sum(1).min()),
            "mass_max": float(mass.sum(1).max()),
        }

    def data(self, name):
        aliases = {
            "root_link_pos_w": "root_pos_w",
            "root_link_quat_w": "root_quat_w",
            "root_link_lin_vel_b": "root_lin_vel_b",
            "root_link_lin_vel_w": "root_lin_vel_w",
            "root_link_ang_vel_b": "root_ang_vel_b",
            "root_link_ang_vel_w": "root_ang_vel_w",
            "body_link_pos_w": "body_pos_w",
        }
        data = self.robot.data
        if hasattr(data, name):
            value = tensor(getattr(data, name))
            if self.native and name == "root_link_quat_w":
                # IsaacLab 3 uses xyzw; expose the common task's wxyz contract.
                value = value[:, [3, 0, 1, 2]]
            return value
        return tensor(getattr(data, aliases.get(name, name)))

    def reset(self, ids, q, velocity, yaw, xy):
        root = torch.zeros(len(ids), 7, device=self.device)
        root[:, :3] = self.origins[ids]
        root[:, 2] += self.spawn_z
        root[:, :2] += xy
        root[:, 3] = torch.cos(yaw / 2)
        root[:, 6] = torch.sin(yaw / 2)
        if self.native:
            root[:, 3:7] = root[:, [4, 5, 6, 3]]
            self.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
            self.robot.write_root_velocity_to_sim_index(
                root_velocity=velocity, env_ids=ids
            )
            self.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
            self.robot.write_joint_velocity_to_sim_index(
                velocity=torch.zeros_like(q), env_ids=ids
            )
        else:
            self.robot.write_root_pose_to_sim(root, env_ids=ids)
            self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        self.robot.reset(ids)
        self.sensor.reset(ids)
        self.sim.forward()
        self.robot.update(0.005)

    def step(self, force):
        if self.native:
            self.robot.actuators.target_command.set_effort_index(value=force)
        else:
            self.robot.set_joint_effort_target(force)
        self.robot.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(0.005)
        self.sensor.update(0.005)

    def forces(self):
        # mjlab primary=robot, secondary=terrain reports robot-on-terrain
        # forces; IsaacLab reports the opposite force acting on the robot.
        return -tensor(self.sensor.data.net_forces_w)

    def force_history(self):
        return -tensor(self.sensor.data.net_forces_w_history).permute(0, 2, 1, 3)

    def air_time(self):
        return tensor(self.sensor.data.current_air_time)

    def push(self, ids):
        velocity = torch.cat(
            (
                self.data("root_link_lin_vel_w")[ids],
                self.data("root_link_ang_vel_w")[ids],
            ),
            1,
        ).clone()
        velocity[:, :2] = torch.empty(len(ids), 2, device=self.device).uniform_(
            -0.35, 0.35
        )
        if self.native:
            self.robot.write_root_velocity_to_sim_index(
                root_velocity=velocity, env_ids=ids
            )
        else:
            self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)
        self.sim.forward()
        self.robot.update(0.005)

    def close(self):
        if self.native:
            self.launcher.__exit__(None, None, None)
        else:
            # The standalone process exits after training; native Kit teardown
            # hangs on this installed Isaac Sim 4.5. Results are already saved.

            self.sim.clear_all_callbacks()
            print(
                "PhysX training resources saved; skipping known hanging Kit teardown.",
                flush=True,
            )
