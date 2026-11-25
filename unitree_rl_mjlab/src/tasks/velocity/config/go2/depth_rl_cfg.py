"""PPO runner config for the Go2 depth velocity task."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

_DEPTH_CNN_CFG = {
  "output_channels": [16, 32, 64],
  "kernel_size": [5, 3, 3],
  "stride": [2, 2, 2],
  "padding": "zeros",
  "activation": "elu",
  "max_pool": [False, False, False],
  "global_pool": "avg",
}


def unitree_go2_depth_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Build PPO with a proprio/CNN actor and privileged-state critic."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      class_name="CNNModel",
      cnn_cfg=_DEPTH_CNN_CFG,
      hidden_dims=(2048, 1024, 512, 256, 128),
      activation="elu",
      # CNNModel updates statistics for 1D groups only; the 2D camera bypasses it.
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
    obs_groups={"actor": ("actor", "camera"), "critic": ("critic",)},
    experiment_name="go2_depth_velocity",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
    upload_model=False,
  )


def unitree_go2_depth_privileged_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO whose ACTOR is a plain MLP over the clean critic group (KD teacher route).

  PF2b: the privileged actor reads a scan-like 1222 vector (261 critic terms +
  961 forward-scan rays), not the camera, so the hyperparameters are the Go2
  scan PPO's (rl_cfg.unitree_go2_ppo_runner_cfg: lr 1e-3 adaptive, desired KL
  0.01, clip 0.2, entropy 0.01, MLP 512/256/128, 24 steps/env, 5 epochs,
  4 minibatches, gamma 0.99, lam 0.95, 10001 iterations). The produced actor is
  the checkpoint `trudi.supervision.load_privileged_ppo_teacher` consumes; the
  hidden dims, activation and normalizer are pinned there, so this cfg must not
  drift from them.
  """
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      class_name="MLPModel",
      hidden_dims=(512, 256, 128),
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
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    obs_groups={"actor": ("critic",), "critic": ("critic",)},
    experiment_name="go2_depth_privileged_velocity",
    save_interval=100,
    num_steps_per_env=24,
    max_iterations=10001,
    upload_model=False,
  )
