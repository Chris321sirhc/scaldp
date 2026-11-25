"""The `scripts/view.py` parser and the dispatch for migrated families.

`scripts/view.py` stays the command. It parses through `build_parser`, runs
`prepare`, dispatches the legacy families (moe, dp, nav) itself and hands the
rest to `dispatch`.
"""

from __future__ import annotations

import argparse

from scaldp.playback import shared
from scaldp.playback.adapters import depth, ppo, rsl, trudi

# The four karam_specialist families; each names one manifest expert viewed in
# the task it was trained in (`record.task_id`).
SPECIALIST_FAMILIES = ("stairs", "slopes", "rough", "waves")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="view.py",
        description="View a recorded run, checkpoint or W&B id; legacy --family routes remain available.",
    )
    parser.add_argument(
        "--family",
        required=False,
        choices=(
            "trudi",
            "depth",
            "ppo",
            "moe",
            "dp",
            "nav",
            "rsl",
            *SPECIALIST_FAMILIES,
        ),
        help="trudi: a Base TruDi diffusion checkpoint; depth: a Go2 depth PPO/TruDi checkpoint; ppo: a PPO expert; moe: "
        "the teacher-side MoE demonstrator; dp/nav: the DP viewers (nav also "
        "replays hierarchical PPO); rsl: local rsl_rl/safe_rl checkpoints via "
        "play.py; or a specialist family name, which views that manifest "
        "expert in the task it was trained in",
    )
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument(
        "--run", help="run directory; derive policy and task from its records"
    )
    sources.add_argument(
        "--checkpoint", help="checkpoint with recorded source metadata"
    )
    sources.add_argument(
        "--wandb-run",
        help="W&B id or entity/project/id; resolve locally, or download with --download",
    )
    sources.add_argument("--run-id", help="exact run_id in a trusted local run table")
    sources.add_argument(
        "--pair", nargs=2, metavar=("ID_A", "ID_B"),
        help="two run-table IDs; independent viewers on --port and --port + 1",
    )
    parser.add_argument(
        "--run-table", help="trusted results run-table pickle; default SCALDP_RUN_TABLE",
    )
    parser.add_argument(
        "--run-root",
        action="append",
        default=[],
        help="local root to search for W&B identity",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="download the selected W&B run's recorded files into --cache",
    )
    parser.add_argument("--cache", default="logs/playback-cache")
    parser.add_argument(
        "--describe",
        action="store_true",
        help="print resolved source; no simulator or browser",
    )
    parser.add_argument("--terrain-family", choices=SPECIALIST_FAMILIES)
    parser.add_argument("--terrain-row", type=int)
    parser.add_argument(
        "--no-scan-vis",
        action="store_true",
        help="hide terrain scan points in run-driven playback",
    )
    parser.add_argument(
        "--no-waves-spawn-lift",
        action="store_true",
        help="use historical native waves spawns in run-driven playback",
    )
    parser.add_argument(
        "--all-terrains",
        action="store_true",
        help="explicit compatible mixed terrain transfer, preserving source inputs/actions",
    )
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="bounded real reset/step and tile-switch smoke without Viser",
    )
    parser.add_argument(
        "--task",
        help="mjlab task id, e.g. Unitree-G1-Stairs (required for trudi/depth; for ppo "
        "optional when --family names a specialist or the manifest resolves it)",
    )
    parser.add_argument(
        "--robot",
        choices=("g1", "go2"),
        default=None,
        help="(PPO specialists / rsl *-spec) robot; infer from --task, else g1",
    )
    parser.add_argument(
        "--ckpt",
        help="checkpoint path (required for trudi/depth; for ppo optional, overriding "
        "the specialist manifest)",
    )
    parser.add_argument(
        "--profile",
        choices=trudi.SUPPORTED_PROFILES,
        help="(trudi) Base profile the checkpoint must match; when omitted the "
        "checkpoint's own profile is used",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--no-teleop", action="store_true", help="sliders only, no hotkeys"
    )
    parser.add_argument(
        "--lin-x", type=float, default=1.0, help="+vx magnitude per press"
    )
    parser.add_argument(
        "--ang-z", type=float, default=1.0, help="+wz magnitude per press"
    )
    parser.add_argument(
        "--lateral-max",
        type=float,
        default=0.0,
        help="unlock strafing to +/- this value; the terrain tasks train with "
        "lin_vel_y pinned to 0, so anything above 0 is out of distribution",
    )
    shared.add_hold_command_args(parser)
    parser.add_argument(
        "--clip",
        type=float,
        help="(ppo) bound actions to [-CLIP, CLIP]; use 1.0 to match the "
        "diffusion actor's range",
    )
    parser.add_argument(
        "--terrain-level",
        type=int,
        help="(trudi/depth) restrict the play grid to training curriculum band N "
        "(row N = difficulty [N/10, (N+1)/10)); default: the modal row of the "
        "terminal monitor found next to the checkpoint, else the full range",
    )
    parser.add_argument(
        "--sampler",
        choices=("ode", "sde"),
        default="ode",
        help="(depth) diffusion sampler",
    )
    parser.add_argument(
        "--monitor-current-json",
        help="(trudi) terminal monitor_current report describing the checkpoint's "
        "training curriculum; when omitted, one is looked up next to the "
        "checkpoint",
    )
    # ---- Batch F2 families (moe / dp / nav / rsl) ----
    parser.add_argument(
        "--terrain",
        help="(dp, nav) terrain the robot is dropped on; choices are "
        "family-specific: dp flat|rough|pyramid|inverted, nav flat|obstacles",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        help="environment count; family default when omitted "
        "(moe 1, dp 1, nav 4, rsl play 1, nav replay 4)",
    )
    parser.add_argument(
        "--episode-length-s",
        type=float,
        help="(dp, nav) episode length; family default when omitted",
    )
    parser.add_argument("--seed", type=int, default=0, help="(moe) seed everything")
    parser.add_argument(
        "--server-url",
        help="(dp, nav) DP policy-server URL; default http://127.0.0.1:<server-port>",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        help="(dp, nav) policy-server port; defaults 8790 (dp) / 8791 (nav)",
    )
    parser.add_argument(
        "--host-port",
        type=int,
        default=18080,
        help="host port Viser is reached on for host-side launches (rsl, nav "
        "replay, dp/nav two-container bridges); in-container viewers always "
        "bind --port",
    )
    parser.add_argument(
        "--inference-steps",
        type=int,
        default=10,
        help="(dp, nav) DDPM steps; lower=faster (trained=100)",
    )
    parser.add_argument(
        "--quantize-depth",
        action="store_true",
        help="(dp) round-trip depth through uint8",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        help="(dp) override the checkpoint's n_action_steps; 1 = the A1 "
        "per-step regime the corrected policy was evaluated under",
    )
    parser.add_argument(
        "--low-level-policy-path",
        help="(nav) run dir of the frozen low-level walker (repo-relative or "
        "absolute); defaults to the canonical flat-ppo-lateral0",
    )
    parser.add_argument(
        "--blend",
        action="store_true",
        help="(moe) start in soft (mixture) mode; the GUI toggles it live either way",
    )
    parser.add_argument(
        "--blend-temperature",
        type=float,
        default=1.0,
        help="(moe) initial softmax temperature over the score vector",
    )
    parser.add_argument(
        "--oracle-margin",
        type=float,
        default=1.0,
        help="(moe) score given to the routed specialist; 0 elsewhere. Only the "
        "margin/temperature ratio matters, and only in soft mode",
    )
    parser.add_argument(
        "--force-specialist",
        default="oracle",
        help="(moe) start with a manual override instead of the oracle: "
        "stairs|slopes|rough|waves",
    )
    parser.add_argument(
        "--strict-grid",
        action="store_true",
        help="(moe) fail closed when the robot leaves the grid instead of "
        "holding the last route (matches the recording dispatcher)",
    )
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="(moe) headless check: step this many times hard, then the same "
        "soft, and print JSON instead of serving viser",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="(dp, nav) run only the in-container viewer half — what the "
        "two-container orchestrator's second step runs",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="(nav) replay a hierarchical nav PPO policy via play.py, paired "
        "with its walker, instead of the DP bridge",
    )
    parser.add_argument(
        "--alias",
        help="(rsl) profile or manifest alias: <family>-spec, <family>-ft / "
        "teacher-v2 (retired), flat|rough|pyramid|inverted[-pyramid], or "
        "<terrain>-<algo> for safe_rl; (nav replay) flat|obstacles|blindrough",
    )
    parser.add_argument(
        "--algo",
        choices=("ppo", "safe"),
        help="(rsl) force the framework instead of inferring it from the "
        "checkpoint path",
    )
    parser.add_argument(
        "--train-cfg",
        help="(rsl) safe_rl algo config when the run path does not name it, "
        "e.g. configs/safe_rl/p3o.yaml",
    )
    parser.add_argument(
        "--walker",
        help="(nav replay) walker run dir when pairing explicitly with "
        "--task and --ckpt",
    )
    parser.add_argument(
        "--play-args",
        nargs="*",
        default=[],
        help="(rsl, nav replay) extra arguments passed through to play.py",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="(rsl, nav replay) print the resolved container command and skip podman",
    )
    return parser


def prepare(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    run_driven = any((args.run, args.checkpoint, args.wandb_run, args.run_id, args.pair))
    if not run_driven and args.family is None:
        raise SystemExit(
            "choose --run, --run-id, --pair, --checkpoint, --wandb-run, or a legacy --family"
        )
    if run_driven and (args.family is not None or args.ckpt is not None):
        raise SystemExit("run sources cannot be combined with legacy --family/--ckpt")
    if args.download and not args.wandb_run:
        raise SystemExit("--download requires --wandb-run")
    if run_driven and (
        args.clip is not None
        or args.terrain_level is not None
        or args.monitor_current_json is not None
    ):
        raise SystemExit(
            "run-driven playback uses the source action map and --terrain-row; legacy clip/row-narrowing flags cannot be combined"
        )
    if run_driven and args.num_envs not in (None, 1):
        raise SystemExit("interactive playback uses one environment")
    if args.headless_steps < 0:
        raise SystemExit("--headless-steps must be nonnegative")
    if args.robot is not None and not (
        args.family in ("ppo", *SPECIALIST_FAMILIES)
        or (
            args.family == "rsl"
            and args.alias in tuple(f"{family}-spec" for family in SPECIALIST_FAMILIES)
        )
    ):
        raise SystemExit("--robot is supported only for PPO and rsl *-spec routes")
    shared.prepare_repo_paths()
    return args


def dispatch(args: argparse.Namespace) -> None:
    if args.family == "trudi":
        trudi.main(args)
    elif args.family == "depth":
        depth.main(args)
    elif args.family == "rsl":
        rsl.main(args)
    else:
        # `ppo` or a specialist family name; the specialist selection rides the
        # family so `--family waves` views the waves expert where it trained.
        ppo.main(args, args.family if args.family != "ppo" else None)
