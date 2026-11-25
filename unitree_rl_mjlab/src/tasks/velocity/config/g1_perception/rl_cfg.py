"""RL config for the Unitree G1 depth-perception velocity task.

The actor is a CNN-fusion model: a PHP-style depth CNN encodes the ``camera``
observation group, whose latent is concatenated with the 1D proprioception
(``actor`` group) and fed to an MLP head. The critic stays a plain MLP over the
privileged ``critic`` group (which retains the ray-cast height scan).
"""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

# PHP depth backbone: Conv 1->16 (k5,s2) -> 16->32 (k3,s2) -> 32->64 (k3,s2),
# ELU, then global average pool. The GAP latent (64-d) is fed to the MLP head;
# PHP's explicit Linear 64->32 bottleneck is folded into that head.
_VISION_CNN_CFG = {
  "output_channels": [16, 32, 64],
  "kernel_size": [5, 3, 3],
  "stride": [2, 2, 2],
  "padding": "zeros",
  "activation": "elu",
  "max_pool": [False, False, False],
  "global_pool": "avg",
}


def unitree_g1_perception_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO runner for the G1 depth-perception velocity task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      class_name="CNNModel",
      cnn_cfg=_VISION_CNN_CFG,
      # PHP actor MLP head: [2048, 1024, 512, 256, 128].
      hidden_dims=(2048, 1024, 512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=3.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    obs_groups={
      "actor": ("actor", "camera"),
      "critic": ("critic",),
    },
    experiment_name="g1_velocity_perception",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
    # Keep policy artifacts local; nothing is uploaded to W&B.
    upload_model=False,
  )
