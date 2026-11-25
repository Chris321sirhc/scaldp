"""RSL-RL PPO configurations for the classic forward-run tasks."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def ant_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO runner config for the Ant task (compact MLP, classic-control style)."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(400, 200, 100),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(400, 200, 100),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.0,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="ant",
    save_interval=50,
    num_steps_per_env=32,
    max_iterations=1000,
  )


def humanoid_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO runner config for the Humanoid task (IsaacLab ``HumanoidPPORunnerCfg``).

  Same MLP and PPO schedule as the Ant, but with IsaacLab's humanoid values: a
  heavier value-loss coefficient and observation normalization (the 87-dim obs
  mixes metres, rad/s and log-scaled contact forces).
  """
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(400, 200, 100),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(400, 200, 100),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=2.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.0,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="humanoid",
    save_interval=100,
    num_steps_per_env=32,
    max_iterations=1000,
  )
