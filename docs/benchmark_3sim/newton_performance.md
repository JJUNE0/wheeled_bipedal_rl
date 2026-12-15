# Current Newton performance diagnosis (2026-12-16)

The current native Newton/Kamino PADMM training run is slower than the saved
mjlab flat_s2 run. This is a comparison of these implementations/settings,
not an engine-only ranking: USD geometry and CHN4 physics differ, and Newton
uses host-mapped replay while the old mjlab run used GPU replay.

Both use 4096 environments, batch 16384, 4 critic updates/vector step, Actor
69 / Critic 75. Adjacent `kind=train` CSV rows after 10M transitions give
the following median rates, excluding evaluation intervals:

| Metric | Existing mjlab flat_s2 | Current Newton |
|---|---:|---:|
| Training transitions/s | 64,897 | 11,842 |
| Vector steps/s | 15.84 | 2.89 |
| Periodic evaluation | about 16.6 s | about 188–195 s |

The current Newton training path is about 5.5x slower. CUDA graph capture and
torch.compile are enabled; the GPU was at 99% utilization, so this is not
an idle or stopped process.

## Short isolated rollout profile

The existing training process was SIGSTOP-paused, retaining all model,
optimizer, and replay state. A separate 4096-env deterministic rollout of
the 15,000-step checkpoint ran with the same native physics/DR adapter.
The controller resumed training in a `finally` block after 45.33 seconds;
training progression was checked afterward. No solver setting was changed.

`lab/newton/scripts/profile_env.py` measured 20 warmup steps, 40 normal steps,
then 40 instrumented steps. This measures environment rollout, not SAC++
gradient/replay cost. Synchronized timers/cProfile add overhead; phase
measurements are inclusive and must not be summed across nested scopes.

| Rollout component | ms/policy step |
|---|---:|
| Normal rollout total | 197.66 |
| Instrumented rollout total | 230.39 |
| Solver/collision (`sim.step`, 4 substeps) | 185.79 |
| Entire physics adapter (includes preceding row) | 188.48 |
| Episode reset / loop FK | 33.39 |
| Observations (Actor + Critic) | 1.81 |
| Contact sensor update | 0.98 |
| Commands | 0.55 |

Thus solver/collision occupies about 81% of the instrumented rollout and
reset/FK another 14%. Python observation assembly is not the primary
bottleneck in this measurement. The profile does not separate collision
detection from the PADMM solve inside the captured physics graph.

## Next optimization targets

- Profile individual collision/solver GPU kernels before assigning the
  solver/collision time to either one.
- Test conditional graph execution with the same maximum iterations and
  tolerances. The installed IsaacLab KaminoPADMMCfg defaults to
  `max_iterations=100`, tolerances `1e-4`, `use_graph_conditionals=False`;
  outer physics graph capture is independently enabled.
- Investigate repeated loop-FK reset cost and contact allocation from actual
  peak contact counts, validating loop residuals/overflow after any change.
- Measure the learner/replay path separately; host-mapped replay is an
  additional difference from the historical mjlab run.
- A DVI trial is a separate solver experiment. It must pass the original
  dynamics/contact/4-bar checks before its speed or policy quality is compared.

The [official Kamino 1.8 documentation](https://newton-physics.github.io/newton/1.8.0/solvers/kamino.html)
describes PADMM as slower and more robust, and DVI as generally faster with
a different constraint-solving approximation. The
[Newton performance guide](https://newton-physics.github.io/newton/stable/guide/performance.html)
also calls for measuring collision, solver, and host synchronization costs
before changing physics-related settings.

Generated evidence (Git ignored):

- `lab/logs/checks/newton_vs_mjlab_performance.json`
- `lab/logs/checks/newton_rollout_profile.json` and `.txt`
- `lab/logs/checks/newton_profile_pause.json`
