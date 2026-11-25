"""Host-side contracts for the MoE viser demonstrator.

Everything here runs without torch, mjlab, or a GPU: the demonstrator's routing
half is deliberately plain Python (see ``scripts/viewers/moe.py``), and the
one test that needs the simulator config is skipped unless mjlab is importable.
What CANNOT be covered here is the part that needs a GPU session — building the
env, loading the four specialists, and confirming that the env's own softmax
matches :func:`routed_weight`. That is what ``--smoke-steps`` is for.

The keyboard half is covered the same way: a fake viser server proves which
commands get registered and what their callbacks do to the sliders. Pressing a
key in a real browser is still not covered anywhere and is the open follow-up
this viewer shares with ``scripts/view_ppo_oracle_router.py``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.ppo_router_demo import OutOfGridError, build_column_map
from scripts.view import build_parser
from scripts.viewers.moe import (
    ORACLE,
    OracleScoreRouter,
    _build_moe_gui,
    resolve_specialist_paths,
    routed_weight,
    teleop_cfg,
)
from scripts.viewers import moe
from scripts.viewers.shared import (
    _ANG_Z,
    _DRIVE_KEYS,
    _HOTKEY_HELP,
    _LIN_X,
    TeleopCfg,
    teleop_banner,
)
from scripts.viewers import shared as view_shared
from scripts.viewers.trudi import checkpoint_identity, checkpoint_sha256
from scaldp.supervision.manifests import CANONICAL_FAMILIES, DEFAULT_TEACHER_MANIFEST


def _parse(*flags: str):
    """Parse moe flags through view.py's one parser (the entry-point contract)."""
    return build_parser().parse_args(["--family", "moe", *flags])


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / DEFAULT_TEACHER_MANIFEST
GRID = dict(num_rows=5, num_cols=10, size_x=8.0, size_y=8.0)
# Viser 1.0.30 drives the camera with these; a robot key that overlapped one
# would move both at once (scripts/viewers/shared.py).
VISER_CAMERA_KEYS = frozenset(
    {"w", "a", "s", "d", "q", "e", "arrowup", "arrowdown", "arrowleft", "arrowright"}
)
SUB_TERRAINS = {
    "flat": SimpleNamespace(proportion=0.2),
    "pyramid_stairs": SimpleNamespace(proportion=0.2),
    "hf_pyramid_slope": SimpleNamespace(proportion=0.2),
    "random_rough": SimpleNamespace(proportion=0.1),
    "wave": SimpleNamespace(proportion=0.3),
}


def _router(**overrides) -> OracleScoreRouter:
    kwargs = dict(GRID)
    kwargs.update(overrides)
    return OracleScoreRouter(
        CANONICAL_FAMILIES,
        build_column_map(SUB_TERRAINS, GRID["num_cols"]),
        **kwargs,
    )


def _column_centre(col: int) -> float:
    """A y coordinate safely inside `col` for the shared grid geometry."""
    return -GRID["num_cols"] * GRID["size_y"] / 2.0 + (col + 0.5) * GRID["size_y"]


class _FakeHandle:
    """One viser GUI handle: the attributes `create_gui` touches, plus callbacks.

    Viser's real handles push to a browser. These only need to remember a value
    and hand back the callback, which is enough to prove what each hotkey does.
    """

    def __init__(self, kind: str, label: str, **fields) -> None:
        self.kind = kind
        self.label = label
        self.disabled = False
        self.__dict__.update(fields)
        self._callbacks: list = []

    def _register(self, callback):
        self._callbacks.append(callback)
        return callback

    # viser exposes three names for the same "call me back" idea.
    on_update = on_click = on_trigger = _register

    def fire(self) -> None:
        for callback in self._callbacks:
            callback(None)


class _FakeGui:
    def __init__(self) -> None:
        self.handles: list[_FakeHandle] = []
        self.commands: dict[str, str] = {}
        self.folders: list[str] = []

    def _make(self, kind: str, label: str, **fields) -> _FakeHandle:
        handle = _FakeHandle(kind, label, **fields)
        self.handles.append(handle)
        return handle

    @contextlib.contextmanager
    def add_folder(self, name):
        self.folders.append(name)
        yield

    def add_checkbox(self, label, initial_value=False):
        return self._make("checkbox", label, value=initial_value)

    def add_slider(
        self, label, min=0.0, max=1.0, step=0.1, initial_value=0.0, disabled=False
    ):
        return self._make(
            "slider",
            label,
            value=initial_value,
            min=min,
            max=max,
            step=step,
            disabled=disabled,
        )

    def add_dropdown(self, label, options=(), initial_value=None):
        return self._make(
            "dropdown", label, value=initial_value, options=tuple(options)
        )

    def add_button(self, label, icon=None):
        return self._make("button", label)

    def add_markdown(self, content):
        return self._make("markdown", content, content=content)

    def add_command(self, label, hotkey=None):
        self.commands[label] = hotkey
        return self._make("command", label, hotkey=hotkey)


class _FakeServer:
    def __init__(self) -> None:
        self.gui = _FakeGui()

    def handle(self, label: str) -> _FakeHandle:
        matches = [h for h in self.gui.handles if h.label == label]
        if len(matches) != 1:
            raise AssertionError(f"{len(matches)} handles labelled {label!r}")
        return matches[0]


def _moe_runtime() -> dict:
    """Just enough runtime for `_build_moe_gui`: router, action term, terrain cfg.

    With no route resolved yet `_status_text` returns early, so no env is needed.
    """
    return {
        "router": _router(),
        "term": SimpleNamespace(
            cfg=SimpleNamespace(blend=False, blend_temperature=1.0),
            names=CANONICAL_FAMILIES,
        ),
        "terrain_cfg": SimpleNamespace(num_rows=5, num_cols=10),
    }


class MoeSpecialistOrderTests(unittest.TestCase):
    def test_specialist_columns_are_the_locked_label_order(self) -> None:
        # The key order of `policy_paths` becomes SpecialistSelectAction.names, which
        # is the meaning of every column of the score vector. It must be the same
        # locked order every routed tensor in trudi/ uses, not the manifest's.
        paths = resolve_specialist_paths(MANIFEST, ROOT)
        self.assertEqual(tuple(paths), CANONICAL_FAMILIES)
        self.assertEqual(tuple(paths), ("stairs", "slopes", "rough", "waves"))

    def test_resolved_checkpoints_exist_and_hash_verify(self) -> None:
        # resolve_specialist_paths goes through verify_record, so a silent hash
        # mismatch would raise rather than hand a wrong checkpoint to the env.
        for family, path in resolve_specialist_paths(MANIFEST, ROOT).items():
            self.assertTrue(Path(path).is_file(), f"{family}: {path}")


class MoeOracleScoreTests(unittest.TestCase):
    def test_score_row_is_one_hot_on_the_resolved_family(self) -> None:
        router = _router(margin=2.5)
        columns = build_column_map(SUB_TERRAINS, GRID["num_cols"])
        for col, column in enumerate(columns):
            router.routes = []
            rows = router.step([(0.0, _column_centre(col))])
            expected_index = CANONICAL_FAMILIES.index(column.family)
            self.assertEqual(
                rows[0],
                [2.5 if i == expected_index else 0.0 for i in range(4)],
                f"column {col} ({column.sub_terrain})",
            )
            self.assertEqual(rows[0].index(max(rows[0])), expected_index)
            self.assertEqual(router.routes[0].source, "oracle")
            self.assertEqual(router.routes[0].sub_terrain, column.sub_terrain)

    def test_every_env_is_routed_independently(self) -> None:
        router = _router()
        rows = router.step([(0.0, _column_centre(0)), (0.0, _column_centre(9))])
        self.assertEqual([r.family for r in router.routes], ["rough", "waves"])
        self.assertEqual(rows[0].index(max(rows[0])), CANONICAL_FAMILIES.index("rough"))
        self.assertEqual(rows[1].index(max(rows[1])), CANONICAL_FAMILIES.index("waves"))

    def test_switch_count_counts_boundary_crossings_only(self) -> None:
        router = _router()
        router.step([(0.0, _column_centre(0))])  # flat -> rough
        self.assertEqual(router.switch_count, 0)  # first resolution is not a switch
        router.step([(0.0, _column_centre(1))])  # still flat
        self.assertEqual(router.switch_count, 0)
        router.step([(0.0, _column_centre(2))])  # pyramid_stairs
        self.assertEqual(router.switch_count, 1)
        self.assertTrue(router.routes[0].switched)
        router.step([(0.0, _column_centre(2))])
        self.assertEqual(router.switch_count, 1)


class MoeOverrideTests(unittest.TestCase):
    def test_manual_override_forces_one_specialist_for_every_env(self) -> None:
        router = _router()
        router.set_override("stairs")
        rows = router.step([(0.0, _column_centre(0)), (0.0, _column_centre(9))])
        self.assertEqual({r.family for r in router.routes}, {"stairs"})
        self.assertEqual({r.source for r in router.routes}, {"manual"})
        index = CANONICAL_FAMILIES.index("stairs")
        for row in rows:
            self.assertEqual(row.index(max(row)), index)

    def test_override_returns_to_the_oracle(self) -> None:
        router = _router()
        router.set_override("waves")
        router.step([(0.0, _column_centre(0))])
        self.assertEqual(router.routes[0].family, "waves")
        router.set_override(ORACLE)
        router.step([(0.0, _column_centre(0))])
        self.assertEqual(router.routes[0].family, "rough")
        self.assertEqual(router.routes[0].source, "oracle")

    def test_unknown_override_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            _router().set_override("boxes")


class MoeOutOfGridTests(unittest.TestCase):
    def test_leaving_the_grid_holds_the_last_route(self) -> None:
        router = _router()
        router.step([(0.0, _column_centre(2))])
        self.assertEqual(router.routes[0].family, "stairs")
        router.step([(0.0, 400.0)])
        self.assertEqual(router.routes[0].family, "stairs")
        self.assertEqual(router.routes[0].source, "held")
        self.assertEqual(router.held_steps, 1)
        self.assertEqual(router.switch_count, 0)

    def test_strict_grid_fails_closed(self) -> None:
        router = _router(strict_grid=True)
        router.step([(0.0, _column_centre(2))])
        with self.assertRaises(OutOfGridError):
            router.step([(0.0, 400.0)])

    def test_a_first_step_outside_the_grid_always_raises(self) -> None:
        # There is no previous route to hold, so guessing would be inventing one.
        with self.assertRaises(OutOfGridError):
            _router().step([(0.0, 400.0)])


class MoeGridContractTests(unittest.TestCase):
    def test_a_family_without_a_specialist_is_refused_at_construction(self) -> None:
        with self.assertRaises(ValueError):
            OracleScoreRouter(
                ("stairs", "slopes", "rough"),
                build_column_map(SUB_TERRAINS, 10),
                **GRID,
            )

    def test_column_map_length_must_match_the_grid(self) -> None:
        with self.assertRaises(ValueError):
            OracleScoreRouter(
                CANONICAL_FAMILIES, build_column_map(SUB_TERRAINS, 8), **GRID
            )


class MoeBlendMathTests(unittest.TestCase):
    """The soft/hard axis, mirrored without a simulator.

    ``routed_weight`` is only a label for the GUI — the displayed weights come
    from the env — but the relationship it states is the whole point of the
    blend control, so it is pinned here.
    """

    def test_cold_temperature_approaches_the_hard_argmax(self) -> None:
        self.assertAlmostEqual(routed_weight(1.0, 0.05, 4), 1.0, places=6)

    def test_hot_temperature_approaches_the_uniform_average(self) -> None:
        self.assertAlmostEqual(routed_weight(1.0, 1000.0, 4), 0.25, places=3)

    def test_only_the_margin_over_temperature_ratio_matters(self) -> None:
        self.assertAlmostEqual(routed_weight(2.0, 2.0, 4), routed_weight(1.0, 1.0, 4))

    def test_weight_is_monotone_in_temperature(self) -> None:
        weights = [routed_weight(1.0, t, 4) for t in (0.1, 0.5, 1.0, 2.0, 5.0)]
        self.assertEqual(weights, sorted(weights, reverse=True))

    def test_non_positive_temperature_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            routed_weight(1.0, 0.0, 4)


class MoeTeleopContractTests(unittest.TestCase):
    """The viewer must offer the repository's keyboard controls, not its own.

    `viewers/shared.py` is the reference implementation; this viewer imports
    the joystick patch rather than copying it, so these tests assert sameness by
    identity where they can and by content where they cannot.
    """

    def test_the_joystick_is_the_reference_implementation_not_a_copy(self) -> None:
        self.assertIs(moe._patch_velocity_gui, view_shared._patch_velocity_gui)
        self.assertIs(moe.TeleopCfg, view_shared.TeleopCfg)

    def test_drive_keys_are_the_forward_yaw_contract(self) -> None:
        bindings = {
            (key, index, sign)
            for _label, keys, index, sign in _DRIVE_KEYS
            for key in keys
        }
        self.assertEqual(
            bindings,
            {
                ("I", _LIN_X, +1.0),
                ("K", _LIN_X, -1.0),
                ("J", _ANG_Z, +1.0),
                ("L", _ANG_Z, -1.0),
            },
        )

    def test_robot_keys_never_overlap_the_viser_camera(self) -> None:
        robot_keys = {
            key.casefold()
            for _label, keys, _index, _sign in _DRIVE_KEYS
            for key in keys
        } | {"x", "m"}
        self.assertTrue(robot_keys.isdisjoint(VISER_CAMERA_KEYS))

    def test_help_block_documents_every_key_it_binds(self) -> None:
        for _label, keys, _index, _sign in _DRIVE_KEYS:
            for key in keys:
                self.assertIn(f"`{key}`", _HOTKEY_HELP)
        for key in ("`X`", "`M`"):
            self.assertIn(key, _HOTKEY_HELP)

    def test_teleop_defaults_on_and_no_teleop_turns_it_off(self) -> None:
        self.assertTrue(teleop_cfg(_parse()).hotkeys)
        self.assertFalse(teleop_cfg(_parse("--no-teleop")).hotkeys)

    def test_press_magnitudes_come_from_the_command_line(self) -> None:
        cfg = teleop_cfg(_parse("--lin-x", "0.4", "--ang-z", "0.25"))
        self.assertEqual((cfg.lin_x, cfg.ang_z), (0.4, 0.25))
        # This env pins lin_vel_y like every terrain task; the "Max lin_vel_y"
        # slider is the way out, not a flag.
        self.assertEqual(cfg.lateral_max, 0.0)

    def test_startup_banner_is_the_reference_one_under_this_viewer_tag(self) -> None:
        cfg = teleop_cfg(_parse())
        moe = teleop_banner("moe", cfg)
        self.assertEqual(
            moe,
            tuple(l.replace("[trudi]", "[moe]") for l in teleop_banner("trudi", cfg)),
        )
        self.assertTrue(all(line.startswith("[moe] ") for line in moe))
        self.assertIn("first movement key enables manual override", moe[2])

    def test_no_banner_without_hotkeys(self) -> None:
        self.assertEqual(teleop_banner("moe", teleop_cfg(_parse("--no-teleop"))), ())

    def test_checkpoint_identity_includes_profile_format_and_digest(self) -> None:
        digest = "a" * 64
        fields = checkpoint_identity("canonical_reverse_base", 3, digest)
        identity = "  ".join(fields)
        self.assertIn("profile: `canonical_reverse_base`", identity)
        self.assertIn("checkpoint format: `v3`", identity)
        self.assertIn(f"checkpoint SHA-256: `{digest}`", identity)

    def test_checkpoint_metadata_digest_is_reused(self) -> None:
        digest = "B" * 64
        self.assertEqual(
            checkpoint_sha256(
                "does-not-need-to-exist.ckpt",
                {"metadata": {"checkpoint_sha256": digest}},
            ),
            digest.lower(),
        )


class MoeControlPanelTests(unittest.TestCase):
    """The MoE's own controls, and their non-interference with the drive keys."""

    def test_the_moe_panel_binds_no_hotkeys_of_its_own(self) -> None:
        # Nothing in this panel may claim a key: the drive keys and viser's camera
        # already spend the alphabet this viewer can afford.
        server = _FakeServer()
        _build_moe_gui(server, _moe_runtime())
        self.assertEqual(server.gui.commands, {})

    def test_route_dropdown_still_drives_the_override(self) -> None:
        server, runtime = _FakeServer(), _moe_runtime()
        _build_moe_gui(server, runtime)
        route = server.handle("Route")
        self.assertEqual(route.options, (ORACLE, *CANONICAL_FAMILIES))
        route.value = "waves"
        route.fire()
        self.assertEqual(runtime["router"].override, "waves")
        route.value = ORACLE
        route.fire()
        self.assertIsNone(runtime["router"].override)

    def test_blend_toggle_and_its_sliders_still_write_the_action_term(self) -> None:
        server, runtime = _FakeServer(), _moe_runtime()
        _build_moe_gui(server, runtime)
        blend = server.handle("Soft blend (mixture)")
        temperature = server.handle("blend_temperature")
        margin = server.handle("Oracle score margin")
        self.assertTrue(temperature.disabled)
        blend.value = True
        blend.fire()
        self.assertTrue(runtime["term"].cfg.blend)
        self.assertFalse(temperature.disabled)
        self.assertFalse(margin.disabled)
        temperature.value = 0.25
        temperature.fire()
        self.assertEqual(runtime["term"].cfg.blend_temperature, 0.25)
        margin.value = 3.0
        margin.fire()
        self.assertEqual(runtime["router"].margin, 3.0)


@unittest.skipUnless(
    importlib.util.find_spec("mjlab"), "env-config tests require the sim container"
)
class MoeEnvConfigTests(unittest.TestCase):
    """Config-only checks: no GPU, no checkpoint load, no simulation."""

    def _cfg(self, blend: bool = False):
        import sys

        sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "unitree_rl_mjlab")]
        from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_moe_env_cfg

        return unitree_g1_moe_env_cfg(
            resolve_specialist_paths(MANIFEST, ROOT), play=True, blend=blend
        )

    def test_specialists_group_swaps_actions_and_disables_corruption(self) -> None:
        from src.tasks.velocity.mdp.specialist_action import last_specialist_action

        cfg = self._cfg()
        group = cfg.observations["specialists"]
        self.assertFalse(group.enable_corruption)
        self.assertIs(group.terms["actions"].func, last_specialist_action)
        self.assertEqual(group.terms["actions"].params, {"action_term": "specialists"})
        # The actor group keeps mjlab's last_action, which now reports the 4-D
        # score vector -- that difference is the whole reason the group exists.
        self.assertIsNot(
            cfg.observations["actor"].terms["actions"].func, last_specialist_action
        )

    def test_action_space_is_the_four_specialists_in_label_order(self) -> None:
        cfg = self._cfg()
        term = cfg.actions["specialists"]
        self.assertEqual(tuple(term.policy_paths), CANONICAL_FAMILIES)
        self.assertFalse(term.blend)
        self.assertTrue(self._cfg(blend=True).actions["specialists"].blend)

    def test_blend_knobs_are_mutable_at_runtime(self) -> None:
        # The GUI toggles read straight off cfg every control step, so a frozen
        # dataclass here would silently make the hard/soft switch a no-op.
        term = self._cfg().actions["specialists"]
        term.blend = True
        term.blend_temperature = 0.25
        self.assertEqual((term.blend, term.blend_temperature), (True, 0.25))


@unittest.skipUnless(
    importlib.util.find_spec("mjlab") and importlib.util.find_spec("viser"),
    "hotkey registration needs mjlab + viser (sim container)",
)
class MoeTeleopGuiTests(unittest.TestCase):
    """What the patched `create_gui` registers, and what each callback does.

    This is as far as an agent session can take it: the commands and their
    bodies are proven here, but nobody has pressed the keys in a browser.
    """

    def _gui(self, hotkeys: bool = True):
        from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

        moe._patch_velocity_gui(
            TeleopCfg(lin_x=1.0, ang_z=1.0, lateral_max=0.0, hotkeys=hotkeys)
        )
        server = _FakeServer()
        # The MoE demonstrator's own ranges (`_configure_fixed_command`).
        command = SimpleNamespace(
            cfg=SimpleNamespace(
                ranges=SimpleNamespace(
                    lin_vel_x=(-1.0, 2.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)
                )
            )
        )
        UniformVelocityCommand.create_gui(command, "twist", server, lambda: 0)
        return server, command

    def test_every_documented_key_is_registered_as_a_command(self) -> None:
        server, _ = self._gui()
        self.assertEqual(
            server.gui.commands,
            {
                "Forward (+vx)": "I",
                "Back (-vx)": "K",
                "Turn left (+wz)": "J",
                "Turn right (-wz)": "L",
                "Stop (zero)": "X",
                "Toggle manual": "M",
            },
        )

    def test_no_teleop_registers_no_commands_but_keeps_the_sliders(self) -> None:
        server, command = self._gui(hotkeys=False)
        self.assertEqual(server.gui.commands, {})
        self.assertEqual(len(command._joystick_sliders), 3)

    def test_a_drive_key_moves_its_slider_and_claims_manual_control(self) -> None:
        server, command = self._gui()
        sliders = command._joystick_sliders
        self.assertFalse(command._joystick_enabled.value)
        server.handle("Forward (+vx)").fire()
        self.assertEqual(sliders[_LIN_X].value, 1.0)
        # A keypress is an explicit request to drive, so it takes over from the
        # task's own command sampler.
        self.assertTrue(command._joystick_enabled.value)
        server.handle("Back (-vx)").fire()
        self.assertEqual(sliders[_LIN_X].value, -1.0)
        server.handle("Turn right (-wz)").fire()
        self.assertEqual(sliders[_ANG_Z].value, -1.0)
        server.handle("Turn left (+wz)").fire()
        self.assertEqual(sliders[_ANG_Z].value, 1.0)

    def test_a_press_is_clamped_to_the_slider_range(self) -> None:
        # ang_vel_z tops out at 1.0 in this env; a 2 rad/s press must not escape it.
        from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

        moe._patch_velocity_gui(
            TeleopCfg(lin_x=9.0, ang_z=9.0, lateral_max=0.0, hotkeys=True)
        )
        server = _FakeServer()
        command = SimpleNamespace(
            cfg=SimpleNamespace(
                ranges=SimpleNamespace(
                    lin_vel_x=(-1.0, 2.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0)
                )
            )
        )
        UniformVelocityCommand.create_gui(command, "twist", server, lambda: 0)
        server.handle("Turn left (+wz)").fire()
        self.assertEqual(command._joystick_sliders[_ANG_Z].value, 1.0)

    def test_stop_zeroes_every_axis_without_giving_control_back(self) -> None:
        server, command = self._gui()
        server.handle("Forward (+vx)").fire()
        server.handle("Turn left (+wz)").fire()
        server.handle("Stop (zero)").fire()
        self.assertEqual([s.value for s in command._joystick_sliders], [0.0, 0.0, 0.0])
        self.assertTrue(command._joystick_enabled.value)

    def test_toggle_manual_flips_the_override_both_ways(self) -> None:
        server, command = self._gui()
        toggle = server.handle("Toggle manual")
        toggle.fire()
        self.assertTrue(command._joystick_enabled.value)
        toggle.fire()
        self.assertFalse(command._joystick_enabled.value)

    def test_the_help_block_is_shown_in_the_gui(self) -> None:
        server, _ = self._gui()
        self.assertIn(_HOTKEY_HELP, [h.label for h in server.gui.handles])


if __name__ == "__main__":
    unittest.main()
