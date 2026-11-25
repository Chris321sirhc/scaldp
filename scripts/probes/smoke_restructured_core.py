#!/usr/bin/env python3
"""Bounded real-environment CPU collect/update/checkpoint probe for RS P2.

Uses one env, four rollout steps and two updates. Teacher loading is outside
this probe: depth runs the lambda-zero control, paired with the active-kd001
seeded differential. No campaign, logging service or public viewer is started.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def small_grid(cfg):
    terrain = getattr(cfg.scene, 'terrain', None)
    generator = getattr(terrain, 'terrain_generator', None)
    if generator:
        generator.num_rows, generator.num_cols = 2, 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('scan-base', 'go2-depth'), required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--reference-manifest', type=Path)
    parser.add_argument('--logger-fault', choices=('log', 'media', 'missing-key'))
    parser.add_argument('--wandb-mode', choices=('offline', 'disabled'), default='disabled')
    args = parser.parse_args()
    import torch
    from scaldp.trainers.base import create_base_trainer, create_base_trainer_from_checkpoint
    from scaldp.checkpoints.io import (
        load_checkpoint,
        save_checkpoint,
    )
    from scaldp.config import load_config
    from scaldp.envs.mjlab import build_mjlab_env
    from scaldp.runs.lifecycle import RunSession
    import hashlib
    import os

    os.environ['WANDB_MODE'] = args.wandb_mode
    if args.wandb_mode == 'offline':
        os.environ['WANDB_RUN_ID'] = 'p6a-managed-proof'

    cases = json.loads((ROOT / 'configs/architecture/core_smokes.json').read_text())
    case = cases[args.case]
    config = load_config(ROOT / case['config'])
    config['training'].update(rollout_steps=4, epochs=1, minibatches=1)
    config['network'].update(actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4)
    if args.case == 'go2-depth':
        config['guided_distillation']['lambda'] = 0.0
    torch.manual_seed(args.seed)
    args.output_root.mkdir(parents=True, exist_ok=True)
    env = build_mjlab_env(case['task'], 1, args.device, args.seed, play=True, configure_env_cfg=small_grid)
    run_ids, clocks, failure_counts = [], [], {}
    resume_id = None
    try:
        trainer = create_base_trainer(config, 1, args.device)
        raw, craw = env.reset()
        shapes = [list(raw.shape), list(craw.shape)]
        for iteration in range(2):
            for step in range(4):
                a,c = trainer.normalize_collection(raw,craw)
                with torch.no_grad(): action,value = trainer.action_and_value(a,c)
                assert torch.isfinite(action).all()
                nraw,ncraw,reward,term,trunc,_ = env.step(action)
                na,nc = trainer.normalize_collection(nraw,ncraw)
                with torch.no_grad(): _,bootstrap = trainer.action_and_value(na,nc)
                trainer.add_transition(a,c,na,nc,action,reward,term,trunc,value,bootstrap,
                                       torch.zeros(1,dtype=torch.long,device=args.device))
                raw,craw = nraw,ncraw
            metrics = trainer.update()
            for key in ('actor_loss','critic_loss','auxiliary_loss'):
                assert torch.isfinite(torch.tensor(metrics[key])), (key,metrics[key])
            path = args.output_root / f'{args.case}-{iteration}.pt'
            with RunSession.open(
                args.wandb_mode == 'offline', project='scaldp-restructure-smoke',
                run_name='p6a-managed-smoke', config=config,
                log_root=args.output_root, run_dir=args.output_root, resume_id=resume_id,
            ) as session:
                resume_id = session.run_id
                run_ids.append(resume_id)
                if args.logger_fault:
                    # Fault the actual reporting sink, not the learner or checkpoint.
                    original = session._logger
                    class FaultLogger:
                        run_id = original.run_id
                        enabled = original.enabled
                        def log(self, *a, **kw):
                            if args.logger_fault == 'log':
                                raise RuntimeError('injected scalar outage')
                            if args.logger_fault == 'missing-key':
                                raise KeyError('injected_metric')
                            return original.log(*a, **kw)
                        def log_video(self, *a, **kw):
                            if args.logger_fault == 'media':
                                raise ValueError('injected bad video/upload')
                            return original.log_video(*a, **kw)
                        def finish(self):
                            original.finish()
                    session._logger = FaultLogger()
                session.emit_update(lambda: metrics, step=trainer.global_transitions)
                if args.logger_fault == 'media':
                    session.log_video(args.output_root / 'injected.mp4', step=trainer.global_transitions)
                metadata = {} if session.run_id is None else {'wandb_run_id': session.run_id}
                session.write_checkpoint(path, trainer.checkpoint_payload(metadata))
                for kind, count in session.failures.items():
                    failure_counts[kind] = failure_counts.get(kind, 0) + count
            payload = load_checkpoint(path, args.device)
            resume_id = payload.get('metadata', {}).get('wandb_run_id')
            restored,_ = create_base_trainer_from_checkpoint(payload,1,args.device,
                                                             load_training_state=True,restore_rng=True)
            clocks.append([restored.iteration, restored.global_transitions])
            with torch.no_grad():
                expected = trainer.actor.sample(trainer.actor_normalizer(raw),sampler='ode',generator=torch.Generator(device=args.device).manual_seed(17))
                actual = restored.actor.sample(restored.actor_normalizer(raw),sampler='ode',generator=torch.Generator(device=args.device).manual_seed(17))
            assert torch.equal(expected,actual)
            trainer = restored
        receipt = dict(case=args.case,status='PASS',device=args.device,seed=args.seed,num_envs=1,
                       rollout_steps=4,updates=2,observation_shapes=shapes,iteration=trainer.iteration,
                       reference_manifest=str(args.reference_manifest) if args.reference_manifest else None)
        digest = hashlib.sha256()
        for key, value in trainer.actor.state_dict().items():
            digest.update(key.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        receipt.update(parameter_sha256=digest.hexdigest(), run_ids=run_ids, clocks=clocks,
                       logging_failures=failure_counts)
        if args.logger_fault:
            assert sum(failure_counts.values()) >= 2, failure_counts
        assert run_ids[0] == run_ids[1], run_ids
        (args.output_root / f'{args.case}.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)
    finally:
        env.close()

if __name__ == '__main__':
    main()
