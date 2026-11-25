# Terrain protocols

`../configs/suites/go2-terrain-transfer-v1.yaml` defines four conditions:

| Condition | Geometry and starts |
|---|---|
| stairs | Existing native stairs stratified play recipe. |
| slopes | Rebuild the existing Go2 mixed factory with its two slope definitions only. Each declared stratum becomes one physical row with its difficulty band; columns retain the source play-grid count and proportions. |
| mixed | Existing family definitions in a declared 10×20 grid, uniform family shares, physical row pinned, columns round-robin. |
| stairs-starts | The same mixed grid, starts restricted to its stairs columns. Robots can cross into other families. |

Every condition records full generator settings, column families, trial counts and weights,
planned starts by batch, and runtime start stamps. `start_terrain_row` is the physical
row; `stratum` records the suite's row. The subset keeps the mixed factory's difficulty
axis (currently capped at 0.6), while this mixed example declares [0,1]. Equal stratum
numbers do not mean equal difficulty. Fewer trials than eligible columns are refused.
A reporting filter never becomes a rebuilt terrain subset.

`../configs/comparisons/terrain-transfer-illustrative.yaml` attaches one depth policy to
stairs and slopes. Replace its illustrative artifact/source/runtime pins before use.
Preview stays checkpoint-free. Source loading checks the original stairs stamp; target
admission checks the entire actor input/action interface. No slopes depth task ID is added.
Held-out status stays unknown without recorded training terrain coverage. Compare saved
condition outputs with `environment_response_v1`; retain separate condition results.

`g1-mixed-v1.yaml` uses G1's own factory and compatible G1 actors. Ant remains on
`ant-flat-v1.yaml` plain episodes, with unavailable terrain/command metrics carrying reasons.
Frozen untouched mixed factory recipes are in `mixed-factory-facts-v1.json`; capture script
and validation provenance are in the EF6a report. These are config checks, not runtime proof.

# Existing LeRobot server bridge

`eval.adapters.server.ServerActor` wraps `scripts.dp_client.DPClient`. The caller supplies
an independently verified `PolicyDescription`, owns an exclusive already launched server,
and verifies its model, saved processors and preprocessing flags. The adapter verifies
full ordered observation/action descriptors and the wire/history contract, requires
`server_select_action`, and permits `batch_envs: 1` only. Each episode boundary sends
`POST /reset`. Timeouts poison that actor session; runner cleanup retains failed evidence.
The adapter starts and kills no process. Existing server/image ownership remains in
`scripts/eval_dp.sh` and the locomotion evaluation launch path.

Pass the normalized depth tensor unchanged. The existing server clips `d+0.5` to [0,1],
optionally floors through uint8, repeats three channels, runs saved processors and
`select_action`, then returns the saved-postprocessor action in its declared joint order.
The adapter applies no clipping, scale or reorder; any legacy wrapper clipping must be
represented and verified before admission. It refuses scan-only actors, oracle inputs,
navigation, open-loop replay, plain/gridless protocols and asynchronous batch reset.

The existing G1 locomotion DP uses collector state98/action29; native Go2 depth uses
state45/action12. No approved collector suite and pinned DP processor/action/source
artifact descriptor were supplied for the new CLI. ServerActor is an explicit extension
API, not a new registry loader alias. Legacy DP execution remains on its existing route.
`/contract` cannot prove model identity. Transport doubles and CPU transform checks do
not verify the running server, learned model, saved processors or simulation.
