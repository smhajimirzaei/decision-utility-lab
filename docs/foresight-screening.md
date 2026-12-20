# Follow-up task screening

The trajectory study found only two training states where a candidate beat the reference. The follow-up screened eight Meta-World tasks for cases where action choice could make a measurable difference before collecting data to train new scorers.

## Screening design

Each task had 24 fresh resets across three collection shards. Each reset supplied eight candidate action chunks, with candidate 3 as the reference. Two matched continuations per candidate measured terminal task success through step 400. The reset is the statistical unit.

The frozen rule required reference success between 20% and 80%, at least five resets where a candidate outcome differed from the reference under a matched continuation, and cross-repeat oracle gain of at least five percentage points. The oracle chooses a candidate using one repeat's terminal outcomes and evaluates it on the other repeat, then reverses the repeats. Ties favor the reference when possible. Tasks were taken in the predeclared roster order, with at most four admitted and at least two task families represented.

| Task | Reference successes | Varying resets | Cross-repeat oracle gain | Admission |
|---|---:|---:|---:|---|
| Push | 20 / 48 | 18 / 24 | +41.67 pp | Admitted |
| Plate-slide | 35 / 48 | 14 / 24 | +20.83 pp | Admitted |
| Drawer-open | 31 / 48 | 9 / 24 | +8.33 pp | Admitted |
| Door-open | 34 / 48 | 7 / 24 | +8.33 pp | Admitted |
| Button-press | 44 / 48 | 4 / 24 | 0.00 pp | Below the variation and gain thresholds, above the reference ceiling |
| Faucet-open | 39 / 48 | 8 / 24 | +8.33 pp | Above the reference ceiling |
| Peg-insert-side | 18 / 48 | 18 / 24 | +18.75 pp | Qualified, fifth in priority order |
| Shelf-place | 10 / 48 | 12 / 24 | +27.08 pp | Qualified, sixth in priority order |

Across all eight tasks, the reference succeeded in 231 of 384 paired comparisons. The oracle improved 64 outcomes and worsened zero, an aggregate gain of 16.67 percentage points. Push contributed 20 of the 38 improved outcomes among the four admitted tasks. The oracle uses terminal outcomes, so these figures describe opportunity on the screening resets. A deployable scorer still needs evaluation on fresh resets.

## Learning collection

The follow-up collects short physical prefixes and encodes steps 10, 25, and 50. Within each training or development split, a preassigned subset also gets two matched long continuations per candidate. This lets the scorer arms share the same training supervision, candidate banks, and measured downstream outcomes.

Two verified learning shards contributed 128 training resets and 32 development resets. All 160 supplied short prefixes, and preassigned banks from 24 training and 16 development resets supplied 640 long continuations. The second shard recovered all 80 reset archives and its run summary from stopped storage. Its geometry check held zero groups. These are collection counts. The matched scorer comparison still needs its own results.

The planned comparison pairs a direct scorer with an actual-future scorer and a forecast-trained scorer. A shared-weight input swap probes sensitivity to replacing measured futures with forecasts. Development selects comparators and estimates paired reset-level variance before confirmation sizing.
