"""Observe real native construction; stop before the learner or logger starts."""
import json
import os
from pathlib import Path
import runpy
import sys

if os.environ.get('LOCAL_PROBE_ACTIVE') != '1':
    raise SystemExit('construction observer requires the local probe entrypoint')


def entered(frame, event, arg):
    if event == 'call' and frame.f_code.co_name == 'run_train' and frame.f_code.co_filename.endswith('scripts/train.py'):
        return observe
    return None


def observe(frame, event, arg):
    if event == 'line' and 'env' in frame.f_locals:
        sys.settrace(None)
        env = frame.f_locals['env']
        count = int(frame.f_locals['cfg'].env.scene.num_envs)
        record = dict(site=os.environ['LOCAL_PROBE_SITE'], task=frame.f_locals['task_id'],
                      num_envs=count, wandb_mode=os.environ.get('WANDB_MODE'),
                      image_id=os.environ['LOCAL_PROBE_IMAGE_ID'],
                      source_commit=os.environ.get('SCALDP_COMMIT'),
                      construction_only=True, environment_type=type(env).__name__)
        try:
            if count != int(os.environ['LOCAL_PROBE_NUM_ENVS']) or record['wandb_mode'] != 'offline':
                raise SystemExit('probe count or logging mode differs from the request')
            Path('/launch-evidence/construction.json').write_text(json.dumps(record, indent=2) + '\n')
            print('LAUNCH_ENV_CONSTRUCTED task=' + str(record['task']) + ' ' + json.dumps(record, sort_keys=True), flush=True)
        finally:
            env.close()
        raise SystemExit(0)
    return observe


sys.settrace(entered)
sys.argv[0] = 'scripts/train.py'
runpy.run_path('scripts/train.py', run_name='__main__')
raise SystemExit('native CLI returned without environment-construction evidence')
