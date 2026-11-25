# Go2 depth environment-count options

The final Go2 depth campaign supports two launch settings. The count is selected
for the GPU available at the site; all arms in one campaign use the same setting.

| Option | Environments | Rollout steps | Minibatches | Minibatch size | Iterations at 150M transitions | GPU memory floor |
|---|---:|---:|---:|---:|---:|---:|
| `--envs 4096` | 4096 | 128 | 128 | 4,096 | 287 | 90 GiB (H100 94 GB) |
| `--envs 2048` (B′) | 2048 | 128 | 64 | 4,096 | 573 | 60 GiB (A100 80 GB, H100 PCIe, or H100 94 GB) |

B′ keeps the optimizer schedule: minibatch size is 4,096 in both settings, and the
total gradient-step counts are nearly equal (`287 × 512 ≈ 573 × 256`).

The measurements below are capacity probes, not scored training results. A100
measurements came from `scaldp/logs/herdr-scratch/envcount-probe/report.md`; H100
measurements came from `scaldp/logs/herdr-scratch/envcount-h100/report.md`. The
reports and job-specific logs are retained in the `scaldp` checkout.

## A100 80 GB: B and B′ at 2048 environments

These twelve jobs ran on `dev_gpu_a100_il` (A100 80 GB PCIe, 79 GiB, node `uc2n902`).
Each ran for about 18 minutes and ended `FAILED (0:15)` when the timed leg sent
SIGTERM. None ran out of memory. These are training-only timings; the median skips
the first two metric rows. Projected hours use 573 iterations × median seconds per
iteration, for 150M transitions.

| Recipe | B job | B peak MiB | B s/iter | B projected h | B′ job | B′ peak MiB | B′ s/iter | B′ projected h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mixed-kd` | 7808703 | 41,210 | 93.4 | 14.86 | 7808702 | 47,256 | 82.8 | 13.18 |
| `mixed-am` | 7808705 | 40,598 | 83.2 | 13.24 | 7808704 | 46,078 | 73.5 | 11.69 |
| `stairs-kd` | 7810993 | 42,756 | 91.3 | 14.54 | 7810981 | 48,812 | 80.1 | 12.75 |
| `slopes-kd` | 7810994 | 40,560 | 92.9 | 14.79 | 7810982 | 46,604 | 82.3 | 13.10 |
| `rough-kd` | 7810995 | 40,786 | 93.7 | 14.91 | 7810983 | 46,842 | 83.0 | 13.21 |
| `waves-kd` | 7810996 | 40,594 | 96.1 | 15.30 | 7810984 | 46,650 | 85.8 | 13.65 |

The H100 comparison for these B/B′ recipes below used eval and video settings that
the A100 probe did not. Times are therefore not strictly like-for-like.

## H100 94 GB: 4096, B, and B′

All 24 jobs ran on `gpu_h100_short` with an NVIDIA H100 (95,830 MiB). No job ran out
of memory. The table gives peak training memory; eval-window memory was not measured.
Projected hours use 287 iterations at 4096 environments and 573 at 2048. They exclude
eval time.

| Recipe | Setting | Job | Peak MiB | Median s/iter | Projected h |
|---|---|---:|---:|---:|---:|
| `mixed-kd` | 4096 | 7813520 | 82,216 | 99.7 | 7.95 |
| `mixed-kd` | B (diagnostic) | 7813521 | 42,374 | 61.6 | 9.80 |
| `mixed-kd` | B′ | 7813522 | 48,084 | 53.2 | 8.47 |
| `mixed-am` | 4096 | 7813523 | 81,337 | 90.0 | 7.17 |
| `mixed-am` | B (diagnostic) | 7813524 | 41,442 | 53.3 | 8.48 |
| `mixed-am` | B′ | 7813525 | 46,530 | 48.5 | 7.71 |
| `gaussian-kd` | 4096 | 7813531 | 75,044 | 30.4 | 2.43 |
| `gaussian-kd` | B (diagnostic) | 7813532 | 38,544 | 19.1 | 3.04 |
| `gaussian-kd` | B′ | 7813533 | 40,564 | 17.9 | 2.85 |
| `gaussian-am` | 4096 | 7813534 | 73,452 | 26.1 | 2.08 |
| `gaussian-am` | B (diagnostic) | 7813535 | 38,359 | 17.3 | 2.76 |
| `gaussian-am` | B′ | 7813536 | 39,228 | 15.9 | 2.53 |
| `stairs-kd` | 4096 | 7813537 | 85,956 | 97.4 | 7.76 |
| `stairs-kd` | B (diagnostic) | 7813538 | 43,606 | 59.2 | 9.42 |
| `stairs-kd` | B′ | 7813539 | 49,666 | 51.4 | 8.18 |
| `slopes-kd` | 4096 | 7813540 | 81,351 | 99.4 | 7.93 |
| `slopes-kd` | B (diagnostic) | 7813541 | 41,460 | 61.9 | 9.85 |
| `slopes-kd` | B′ | 7813542 | 47,474 | 52.7 | 8.38 |
| `rough-kd` | 4096 | 7813543 | 81,870 | 100.1 | 7.98 |
| `rough-kd` | B (diagnostic) | 7813544 | 41,676 | 62.0 | 9.87 |
| `rough-kd` | B′ | 7813545 | 47,748 | 52.9 | 8.43 |
| `waves-kd` | 4096 | 7813546 | 80,966 | 98.0 | 7.81 |
| `waves-kd` | B (diagnostic) | 7813547 | 41,818 | 60.9 | 9.70 |
| `waves-kd` | B′ | 7813548 | 47,562 | 53.1 | 8.45 |

The H100 probe enabled eval and training video. The recipe's eval has zero episodes and
no conditions, so it does not measure a real evaluation workload. Only five jobs
produced the requested eval clips, and nine trainer processes aborted; those failures
mean this probe does not establish that the requested eval-with-clip rule works for
every recipe. The capacity and timing measurements are reported separately from that
failed clip check.

## Capacity limits and interpretation

- The 4096 setting peaked at 85,956 MiB on the 94 GB H100, during `stairs-kd` with
  training video enabled. A 4096-env TruDi-KD run on an A100 80 GB ran out of memory
  during graph creation (job `7788860`, peak 80,148 MiB), so the package requires at
  least 90 GiB for 4096.
- At 2048, the largest measured peak was 49,666 MiB on the H100 and 48,812 MiB on the
  A100. The package requires at least 60 GiB for this setting.
- H100 4096 and 2048 projections differ in iteration count and GPU utilization. The
  historical B setting is an unapproved diagnostic: 2048 environments, 128 minibatches,
  and 2,048 samples per minibatch. Ratified B′ uses 2048 environments, 64 minibatches,
  and 4,096 samples per minibatch.
- The 80 GB H100 question has no result: those jobs were cancelled before running.
  The 2048 A100 probe provides A100 timing evidence. The 4096 A100 OOM above came
  from the earlier 2026-10-17 probe.


## A100 checkpoint-grid timing

The A100 planning row is **7.24 h for 56 cells**, projected from one verified
mixed-row TruDi cell in job `7824181` on `dev_gpu_a100_il`. It completed `0:0`
in 1m43s on `uc2n902`, NVIDIA A100 80GB PCIe (81,920 MiB). All 200 requested
episodes and task returns are valid; runtime verification reports `verified: true`.
This is a capacity measurement, not a policy-quality result.

| Quantity | Measured value |
|---|---:|
| Managed evaluator call | 79.046 s |
| Reset-to-close rollout | 11.441 s |
| Fixed cost within the managed call | 67.605 s |
| Preparation before the managed call | 10.108 s |
| Episodes / total episode steps | 200 / 5,752 |
| Mean / maximum episode steps | 28.76 / 125 |
| Runtime batches / vector steps | 1 / 125 |
| Protocol horizon | 1,000 steps |

The smoke policy ended episodes early. The projection keeps fixed cost once per
cell and scales rollout cost to the full horizon:

```text
(67.604630 + 11.440998 × 1000 / 28.76) × 56 / 3600
  = 7.2397736 h → 7.24 h
```

The wrapper delegates the original runtime calls and times the interval after
reset returns until close begins. Environment construction/reset, actor loading,
admission and final summary work stay outside that interval. It changes no
protocol, policy, deployed source byte or receipt. Scaling by mean episode length
is a conservative projection for a full-horizon population; 56 full-horizon cells
were not run. Preparation remains separate; deploy.sh adds a 25 % planning margin
and startup allowance.

The evaluator uses frozen source `26daaac`, native `e1d5183`, OCI digest
`sha256:a580149c25606988f17dcc82f1ebff412272348d01a9f4c06444f80940b17ecf`,
and checkpoint `7783653/model_384.pt` (SHA-256
`cef16887337a356a441b5df30f963eff392c57b209c4ca9eefbba085e34ab492`).
The generated name is
`go2-depth.g1cmd.eval.capacity.trudi-base-mixed-uniformnoise-s0-job7824181`.
Commands, phase output, summary, episodes, runtime verification and hash manifests
are retained under `logs/herdr-scratch/share-envs/` in the lane checkout.

Earlier attempts remain preserved: `7821726` stopped at CLI parsing before rollout;
`7822101` completed 200 verified episodes in an 89.799 s managed call, with mean
length 28.905 steps. Multiplying that entire call by `1000 / 28.905` would also
scale fixed costs, yielding 48.33 h. That loose projection was rejected before
commit; the leg plan uses the measured phase split above.
