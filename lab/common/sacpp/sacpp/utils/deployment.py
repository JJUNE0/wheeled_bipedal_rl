"""Load and export deterministic SAC++ policies with their saved observation normalization."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


def infer_actor_shape(
    actor_sd: dict[str, torch.Tensor],
) -> tuple[int, int, tuple[int, ...]]:
    linear_weights = sorted(
        (
            (int(k.split(".")[1]), v)
            for k, v in actor_sd.items()
            if k.startswith("net.") and k.endswith(".weight")
        ),
        key=lambda item: item[0],
    )
    if not linear_weights:
        raise ValueError("Cannot infer actor MLP dims from actor_state_dict")
    n_obs = int(linear_weights[0][1].shape[1])
    dims = tuple(int(w.shape[0]) for _, w in linear_weights)
    n_act = int(actor_sd["fc_mu.weight"].shape[0])
    return n_obs, n_act, dims


class DeployableSACPPPolicy(nn.Module):
    """Fused (EmpiricalNormalization -> deterministic ReportActor) for playback and ONNX export."""

    def __init__(self, obs_norm: nn.Module, actor: nn.Module):
        super().__init__()
        self.obs_norm = obs_norm
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if hasattr(self.obs_norm, "_mean"):
            obs = (obs - self.obs_norm._mean) / (self.obs_norm._std + self.obs_norm.eps)
        return self.actor(obs)


def load_policy(
    checkpoint: Path, device: torch.device, *, checkpoint_device=None
) -> tuple[DeployableSACPPPolicy, dict]:
    from sacpp.networks.actors import ReportActor
    from sacpp.utils.normalization import EmpiricalNormalization

    # Playback tools can keep unused critic/metadata tensors on the CPU while
    # constructing only the actor and its normalizer on the inference device.
    ckpt = torch.load(
        str(checkpoint),
        map_location=device if checkpoint_device is None else checkpoint_device,
        weights_only=False,
    )
    actor_sd = ckpt["actor_state_dict"]
    n_obs, n_act, dims = infer_actor_shape(actor_sd)
    actor = ReportActor(n_obs=n_obs, n_act=n_act, dims=dims, device=device)
    actor.load_state_dict(actor_sd)
    actor.eval()

    norm_sd = ckpt.get("obs_normalizer_state")
    if norm_sd is not None:
        obs_norm = EmpiricalNormalization(shape=n_obs, device=device)
        obs_norm.load_state_dict(norm_sd)
        obs_norm.eval()
    else:
        obs_norm = nn.Identity()

    policy = DeployableSACPPPolicy(obs_norm, actor).to(device).eval()
    return policy, ckpt


def export_onnx(policy: DeployableSACPPPolicy, n_obs: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_policy = policy.to("cpu").eval()
    dummy = torch.zeros(1, n_obs, dtype=torch.float32)
    torch.onnx.export(
        cpu_policy,
        (dummy,),
        str(out_path),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    test_x = torch.randn(4, n_obs, dtype=torch.float32)
    with torch.no_grad():
        pt_y = cpu_policy(test_x).numpy()
    ort_y = sess.run(None, {"obs": test_x.numpy()})[0]
    max_diff = float(np.abs(pt_y - ort_y).max())
    print(
        f"[EXPORT] ONNX written to {out_path} (n_obs={n_obs}, max_abs_diff={max_diff:.2e})"
    )
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX numerical mismatch: {max_diff}")
