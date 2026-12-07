# Teti bot training history

Teti's center-four-wide bot uses genetic optimization of board scores and neural corrections trained on gameplay rollouts. The latest model uses the relaxed pillar construction objective and a bounded neural correction. It completed 28 of 30 held-out constructions. The updated heuristic alone completed 27 and the original residual completed 22 under the same objective. The latest model reached the separate combo-ready condition on 0 of 30 seeds. [Current model](models/construction-residual.json) · [Construction benchmark](models/construction-test.csv)

## Objectives and experimental setup

The board is 10 columns by 40 rows, with row zero at the bottom. Pillars occupy columns 0–2 and 7–9, and the four-wide well occupies columns 3–6. The experiments used a four-row target and a 30-placement budget. The archived trained beam configurations use depth 2 and width 10. The early search benchmark also tried other depths and widths. The 7-bag greedy pilot preceded the switch to 14-bag.

| Objective | Success condition |
|---|---|
| Original exact setup | Both pillars have exactly four solid rows and the center is empty. |
| Relaxed construction | Both pillars have at least four solid rows, the mean heights differ by at most two rows, and the center holds up to four cells in the bottom two rows with no empty cells beneath them in their columns. Both pillars are hole-free. |
| Combo-ready metric | The exact-height, empty-center setup. The construction benchmark records this separately from construction success. |

The headless runner and browser share the legal moves, hold rules, and seeded piece generator. Search consumes only the visible preview. Rollouts retain known pieces and sample the unseen tail from the remaining 14-bag composition. The seed generator uses seed 467 and produces disjoint pools of 700 training, 150 validation, and 150 test seeds. Validation ranges below use zero-based offsets. Regression validation selects an epoch, gameplay validation selects a correction strength, and the held-out benchmarks score a frozen configuration. [Seed generator](training/seeds.js) · [Objectives](src/bot/objective.js) · [Rollout implementation](training/rollout.js)

## Baselines before weight training

Random sampled uniformly from the same reachable placements available to greedy and beam search, including hold. Greedy scored every immediate placement. Beam search kept a bounded set of continuations and replanned after each move. These 7-bag pilot comparisons used the original exact objective and the hand-set weights. [Agents](src/bot/agents.js) · [Benchmark runner](training/benchmark.js)

- The first browser entry-point comparison used a Node.js test harness and 20 seeds of the form `467 + 7919 × i` for `i = 0…19`. Greedy averaged a final board score of −114.33 versus −909.30 for random. Both completed 0/20 exact setups. A separate Chrome check on seed 467 with a 12-piece limit gave −27 for greedy and −416 for random. Greedy kept the center clear.
- The headless comparison used the first 20 seeds in the training split. Greedy averaged −111.98 versus −940.78 for random, with 0/20 versus 18/20 top-outs. Both completed 0/20 exact setups.
- The lookahead sweep used those same 20 training seeds. It improved final board scores at a higher decision cost. Every configuration recorded 0/20 exact setups and 0/20 top-outs.

| Search | Mean final board score | Mean decision time |
|---|---:|---:|
| Greedy | −111.98 | 3.80 ms |
| Beam, depth 2 / width 5 | −83.68 | 21.62 ms |
| Beam, depth 2 / width 10 | −73.83 | 38.13 ms |
| Beam, depth 3 / width 10 | −58.88 | 75.19 ms |

The original height feature took the absolute error of each pillar's mean height. Before these runs it changed to the sum of the mean absolute errors of the individual columns in each pillar. At a target of four, a pillar with column heights `3, 4, 5` therefore contributes a height error of `2/3`. The early tables report the weighted final board score. The GA tables below report episode fitness on a different scale. [Board features](src/bot/board-features.js) · [Evaluator](src/bot/evaluator.js)

## Original genetic algorithm pilots

The original evaluator penalized pillar height error, left-right imbalance, pillar roughness, buried pillar holes, and center occupancy. The manual weights in that order were `2, 3, 2, 10, 8`. The GA compared candidates using matched episodes and a fixed fitness of `100 × success + 20 × target-cell coverage − 5 × pillar holes − 3 × center cells − 20 × top-out`. Coverage is the fraction of target pillar cells filled. This fitness can give full coverage credit to overbuilt pillars. [Episode fitness](training/fitness.js)

Both pilots used GA seed 467, two elites, a per-weight mutation probability of 0.2, and Gaussian mutation with standard deviation 0.5. Each searched the first 12 training seeds and compared the winner with the manual weights on the first 30 validation seeds. Cached fitness was reused when a weight set reappeared. [Trainer](training/genetic-algorithm.js)

| Run | Population × generations | Distinct weight sets | Training episodes | Training fitness, manual → evolved | Validation fitness, manual → evolved | Validation exact setups, manual → evolved |
|---|---:|---:|---:|---:|---:|---:|
| Greedy, 7-bag | 8 × 6 | 34 | 408 | 1.01 → 4.50 | 1.69 → 0.19 | 0/30 → 0/30 |
| Beam, 14-bag | 6 × 5 | 19 | 228 | 14.90 → 16.68 | 8.87 → 9.92 | 0/30 → 0/30 |

The greedy pilot adjusted roughness to 1.4718 and center occupancy to 8.0512. It logged one validation top-out with the evolved weights. The beam pilot adjusted the hole penalty to 10.6947 and completed one exact setup on its 12 training seeds, as did manual beam. Its weights became the baseline for both original residual runs. [Greedy weight report](models/best-weights.json) · [Beam weight report](models/beam-weights.json)

### Switch from 7-bag to 14-bag

Between the two GA pilots, both greedy weight sets played on the first 60 validation seeds under each randomizer. Each 7-bag shuffle contains one of each tetromino and each 14-bag shuffle contains two of each. Every group finished 0/60 exact setups. The comparison used the same seed IDs across conditions, which generate different piece sequences under the two bag rules.

| Greedy weights | Mean fitness on 7-bag | Mean fitness on 14-bag | Top-outs, 7-bag → 14-bag | Paired fitness change, approximate 95% interval |
|---|---:|---:|---:|---:|
| Manual | 1.27 | −0.32 | 0/60 → 0/60 | −1.59 [−4.62, 1.44] |
| Evolved on 7-bag | 0.39 | 0.77 | 1/60 → 0/60 | +0.38 [−3.18, 3.94] |

The intervals both included zero. The bot default changed to 14-bag and the saved greedy weights were retained. The later beam training was a separate experiment on 14-bag. [Bag implementation](src/mechanics/piece-bag.js)

## Original residual pilot

The residual network takes 453 features from board occupancy, current and preview pieces, hold state, target height, and remaining piece budget. It uses two ReLU layers of widths 128 and 64 and a scalar linear output. The pilot reused the hidden layers from the initialization checkpoint and reset the output layer to zero. [Initialization checkpoint](models/neural-model.json) · [Trainer](training/train-model.py)

The first residual experiment froze the GA beam weights. It predicted the mean utility of three gameplay rollouts minus the GA score, using up to two future placements per rollout. The trainer divided targets by 50 and inference restored that scale before applying alpha. Collection sampled up to three placements every fifth decision.

| Checkpoint | Training examples | Regression validation examples | Best epoch | Best validation MSE | Best alpha | Gameplay selection results on 8 seeds |
|---|---:|---:|---:|---:|---:|---|
| Initial residual | 312 from 18 seeds | 72 from 4 seeds | 44 | 0.074865 | 0.75 | 1/8 exact setups, mean fitness 24.90 |
| Continued residual | 420 from 24 seeds | 60 from 4 seeds | 16 | 0.100241 | 0.25 | 1/8 exact setups, mean fitness 22.79 |

The second fit added 108 examples from six new seeds collected with the incumbent and 10% exploration. The first residual remained the incumbent. The frozen GA scored 11.48 and completed 0/8 on the same gameplay selection seeds. The four regression validation seeds were also among the eight gameplay selection seeds in this pilot. The next run separated those two validation ranges and produced the archived held-out comparison.

## Five round residual run for exact setups

The next run started from the imitation hidden layers again. It calibrated rollout utility to the GA score distribution by matching the training median and interquartile range. It then estimated the difference between that calibrated utility and the GA score. The collection used three rollouts of up to three moves, up to six candidates at each sampled decision, and 10% exploration on training trajectories. Later rounds used the selected network for collection and kept one shard from the previous round for replay. Adam used a learning rate of 0.001, batch size 128, up to 50 epochs, and patience of five. [Training script](training/iterative-training.js) · [Model and run metadata](models/residual-model.json)

| Round | Fresh seeds | Fresh examples | Examples fit, including replay | Best epoch | Validation MSE |
|---|---:|---:|---:|---:|---:|
| 1 | 58 | 10,266 | 10,266 | 1 | 0.068075 |
| 2 | 10 | 1,800 | 2,700 | 0 | 0.094713 |
| 3 | 10 | 1,800 | 1,980 | 0 | 0.094713 |
| 4 | 10 | 1,800 | 1,980 | 0 | 0.094713 |
| 5 | 10 | 1,800 | 1,980 | 0 | 0.094713 |

The 12 regression validation seeds started at offset 30 and the 12 alpha-selection seeds at offset 42. The first checkpoint lowered regression validation MSE from 0.201724 with zero correction to 0.068075. The later rounds retained their starting weights at epoch zero. Their validation labels came from the corrected rollout policy, so their losses describe a different target set from round one. The run collected 17,466 fresh examples across 98 training seeds.

Beam at alpha 1 won the gameplay sweep with 1/12 exact setups and mean fitness 18.21. GA beam at alpha 0 produced 0/12 and 9.10. A separate greedy sweep on the same seeds selected alpha 0.25 with fitness 6.18, compared with 4.43 at alpha 0. Both greedy settings completed 0/12 setups. [First checkpoint](models/residual-initial.json) · [Saved selection results](models/residual-model.json)

### Held-out exact setup benchmark

Eight agents played the same 30 test seeds starting at offset 0. The first and final residual beam checkpoints use identical network parameters. [Per-seed results](models/residual-test.csv)

| Agent | Exact setups | Top-outs | Mean fitness | Mean decision time |
|---|---:|---:|---:|---:|
| Manual greedy | 0/30 | 0/30 | 2.08 | 7.54 ms |
| GA greedy | 0/30 | 0/30 | 1.77 | 5.82 ms |
| GA beam | 0/30 | 0/30 | 9.48 | 61.88 ms |
| Imitation greedy | 0/30 | 1/30 | −84.28 | 6.54 ms |
| Imitation beam | 1/30 | 1/30 | −63.39 | 71.65 ms |
| First residual, greedy | 0/30 | 0/30 | 4.11 | 6.91 ms |
| First residual, beam | 0/30 | 0/30 | 10.31 | 72.65 ms |
| Final residual, beam | 0/30 | 0/30 | 10.31 | 72.49 ms |

Mean fitness rose by 2.33 points for greedy and 0.83 for beam when the correction was active. Exact completions stayed at 0/30 for both GA baselines and both residual search methods. Decision times describe five concurrently running local benchmark processes.

## Construction diagnosis and genetic retraining

On seed 467 the original full-strength residual created a pillar hole at placement five. The old GA evaluator scored that placement at −32.36 and a floor-level center alternative at −55.33. The neural correction widened the difference to −31.01 versus −61.18. The diagnostic tool records feature contributions, raw and applied corrections, and beam continuation scores. [Placement diagnostic](training/diagnose-placement.js)

The construction evaluator rewards completed bottom-up pillar rows up to the target and credits each filled target cell. It penalizes distance from the target, pillar roughness, the squared amount of imbalance beyond two rows, and center occupancy weighted by `(1 + y)²`. It fixes the penalty at 30 points per buried pillar hole and 20 per vertically obstructed center cell. The GA varies the six other weights. Rollout fitness uses the fixed starting coefficients and puts successful constructions at 100 points or higher, unfinished boards from −99 to 99, and top-outs at −100 or lower. [Evaluator](src/bot/evaluator.js) · [Episode fitness](training/fitness.js)

| Run | Population × generations | Train / validation seeds | Distinct weight sets | Training episodes | Validation result |
|---|---:|---:|---:|---:|---|
| Construction GA pilot | 6 × 4 | 10 / 12 | 17 | 170 | Starting weights reached 12/12 and fitness 148.29. The training winner reached 11/12 and 145.22. |
| Construction GA finalist comparison | 7 × 5 | 14 / 16 | 23 | 322 | Starting weights reached 16/16 and fitness 149.41. Each of the three evolved finalists reached 14/16. |

Both validation sets started at offset 54. On the 12-seed pilot set, the original manual and GA beam evaluators completed 6/12 and 7/12 under the relaxed objective. On the 16-seed finalist set, the three evolved finalists scored 138.58, 138.71, and 132.49 in fitness. The finalist comparison retained the starting weights as the rollout teacher. Its six strategic weights were 10 for completed height, 1 for partial progress, 2 for target height error, 5 for excessive imbalance, 2 for roughness, and 0.5 for height-weighted center occupancy. [Selected construction weights and finalist trials](models/construction-weights.json)

## Three round bounded residual run for construction

The construction residual retrained the 453–128–64–1 network on fresh rollout targets. It learns the strategic part of the value and leaves structural penalties in the base evaluator. Training calibrates the strategic utility from the first training dataset, subtracts the current strategic score, and clips the target to ±9 points before normalization. Both training and inference use `9 × tanh(raw correction / 9)` in score units. Alpha scales that bounded output, so at alpha 1 the maximum swing between two otherwise equal strategic scores is 18 points. The search continues to score all reachable placements.

The run collected up to five candidates per decision and labeled each with three rollouts of up to three moves. It used the same Adam settings as the five-round run. Regression validation used 555 states from 12 seeds beginning at validation offset 70. Gameplay alpha selection used 12 different seeds beginning at offset 82. [Bounded trainer](training/train-model.py) · [Model and all alpha trials](models/construction-residual.json)

| Round | Fresh seeds | Fresh examples | Examples fit, including replay | Best epoch | Validation MSE | Gameplay selection |
|---|---:|---:|---:|---:|---:|---|
| 1 | 45 | 4,995 | 4,995 | 6 | 0.667493 | Alpha 0 |
| 2 | 12 | 960 | 1,355 | 2 | 0.655110 | Retained the incumbent at alpha 0 |
| 3 | 12 | 870 | 905 | 9 | 0.621039 | Selected the new checkpoint at alpha 1 |

The run collected 6,825 fresh examples across 69 seeds. The first two selection decisions kept the GA-only policy in use for subsequent data collection. In round three, alpha 1 and alpha 0 each completed 11/12 constructions. Alpha 1 scored 140.39 versus 140.06 and had two overhang-creating moves compared with four at alpha 0 on the 12 seeds. The six alpha values swept in both residual pipelines were 0, 0.1, 0.25, 0.5, 0.75, and 1.

### Held-out construction benchmark

All six agents used the relaxed goal and shared 30 test seeds starting at offset 30. Counts of damage-creating moves include damage that the bot later repaired. All agents recorded zero top-outs. [Per-seed results](models/construction-test.csv)

| Beam evaluator | Constructions | Combo-ready | Hole-creating moves | Overhang-creating moves | Center-only moves | Mean fitness |
|---|---:|---:|---:|---:|---:|---:|
| Original manual | 18/30 | 1/30 | 18 | 37 | 33 | 53.46 |
| Original GA | 18/30 | 1/30 | 17 | 39 | 33 | 53.46 |
| Original residual | 22/30 | 1/30 | 22 | 15 | 12 | 88.49 |
| Construction manual | 27/30 | 0/30 | 6 | 2 | 45 | 138.81 |
| Construction GA | 27/30 | 0/30 | 6 | 2 | 45 | 138.81 |
| Construction residual | 28/30 | 0/30 | 6 | 7 | 54 | 143.19 |

The construction residual finished every episode with zero buried pillar holes and zero center overhang. Compared with the construction heuristic, it gained three successes on seeds the heuristic missed and lost two successes on seeds the heuristic completed. Its paired mean fitness rose by 4.38 points, with five more overhang-creating moves across the 30 games. The benchmark establishes the improvement on the relaxed goal. The separate combo-ready measure is still 0/30 for the new model.

## Reproducing the saved runs

Use Node.js 24 and Python with NumPy from the repository root. The GA and residual trainers write fresh outputs and store the actual seed IDs and selected settings in their reports. Use `--python PATH` to select the Python interpreter or `--resume` with the original data and selection settings to resume the iterative trainer.

### Original baselines and weights

```sh
node training/benchmark.js --agent both --randomiser 7-bag --split train --count 20
node training/benchmark.js --agent compare --randomiser 7-bag --split train --count 20 --depth 2 --beam-width 10
for bag in 7-bag 14-bag; do
  node training/benchmark.js --model models/best-weights.json --randomiser "$bag" --split validation --count 60
done

node training/genetic-algorithm.js --objective-version 1 --agent greedy --randomiser 7-bag \
  --population 8 --generations 6 --games 12 --validation-games 30 --elites 2 --output greedy-replay.json
node training/genetic-algorithm.js --objective-version 1 --agent beam --randomiser 14-bag \
  --population 6 --generations 5 --games 12 --validation-games 30 --elites 2 --output beam-replay.json
```

The benchmark uses the current implementation, so decision timings can differ from the historical measurements. The original objective and 7-bag flags reproduce the early run configurations even though new bot games default to 14-bag.

The original residual pilot used historical label-version-1 shards. The trainer can read those shards. The current rollout generator emits label version 2 for the original objective and version 3 for construction.

### Residual training and paired benchmarks

```sh
node training/iterative-training.js --directory exact-residual-replay --teacher models/beam-weights.json \
  --iterations 5 --initial-count 58 --count 10 --validation-count 12 --validation-offset 30 \
  --selection-offset 42 --candidates 6 --stride 1 --rollouts 3 --horizon 3 --jobs 10
node training/benchmark.js --model models/residual-model.json --initial-residual models/residual-initial.json \
  --greedy-alpha 0.25 --split test --offset 0 --count 30 --csv

node training/genetic-algorithm.js --agent beam --population 7 --generations 5 --games 14 \
  --elites 3 --mutation-stddev 0.35 --validation-games 16 --validation-offset 54 --output construction-ga-replay.json
node training/iterative-training.js --directory construction-residual-replay --teacher construction-ga-replay.json \
  --iterations 3 --initial-count 45 --count 12 --validation-count 12 --validation-offset 70 \
  --selection-offset 82 --candidates 5 --stride 1 --rollouts 3 --horizon 3 --jobs 10
node training/benchmark.js --construction-study --model models/construction-residual.json \
  --split test --offset 30 --count 30 --csv
```

The replay commands write each candidate as `checkpoint.json` and the chosen incumbent as `selected.json` under the corresponding round directory. The benchmark commands use the archived models.

A one-epoch check fit 96 legacy residual examples and validated on 72 examples to verify continued support for label version 1. A three-epoch construction check fit 24 examples and validated on six to verify bounded training and JavaScript model loading. Model selection used the full runs above. The final project suite passed all 40 tests, including browser and headless agreement for the construction residual.

To try the latest trained configuration in the browser, hard-refresh Teti and run the following in DevTools. [Browser and headless quickstart](README.md)

```js
await startTetrisBot({ model: "./models/construction-residual.json", seed: 467 });
```
