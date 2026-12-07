TetrisBot is a CSCI 467 project built on Teti by TitanPlayz100 and contributors. The project adds the placement-search bot, genetic and residual-network training, benchmarks, and bot tests.

## Headless bot benchmarks

The training history records the genetic algorithm pilots, residual checkpoints, and held-out benchmarks. [Teti bot training history](TRAINING.md)

Use Node.js 24 from the repository root. The benchmark runs the same placement rules and piece generator as Teti without opening a browser.

```sh
node training/benchmark.js --seed 467
node training/benchmark.js --split train --count 20 --csv > baseline.csv
```

Greedy and random play each seed by default. Use `--agent greedy`, `--agent random`, or `--agent beam` to run one agent. The default objective is two solid four-row pillars with an empty center within 30 placements. Use `--height 8` or `--height 12` for taller targets and `--max-pieces` to set the budget.

Bot games and new training runs default to 14-bag, with two of each tetromino shuffled together. Use `--randomiser 7-bag` for an earlier baseline, or `startTetrisBot({ randomiser: "7-bag", seed: 467 })` in the browser. Saved models with a recorded randomizer use that setting unless you override it. The original `models/best-weights.json` was trained on 7-bag and uses the current bot default when loaded.

Compare greedy and beam search on the same seeds and evaluation weights:

```sh
node training/benchmark.js --agent compare --split train --count 20 --depth 2 --beam-width 10 --csv > lookahead.csv
```

`startTetrisBot()` uses beam search at depth 2 and width 10 by default. It includes hold, caps depth to the visible preview, and replans after each placement. Run `await startTetrisBot({ seed: 467 })` in DevTools, or pass `agent: "greedy"` to compare with greedy search.

The fixed `train`, `validation`, and `test` splits contain 700, 150, and 150 distinct seeds. An explicit `--split` runs the full split unless you pass `--count`. With `--csv`, per-episode metrics go to standard output and the summary goes to standard error.

## Train the original exact-setup heuristic

The genetic algorithm starts with the manual weights and random candidates. Each candidate plays the same training seeds, and fitness uses fixed rewards for exact setups and target-cell coverage and fixed penalties for holes, center cells, and top-outs. The training winner and manual baseline then play the same validation seeds.

```sh
node training/genetic-algorithm.js --objective-version 1 --population 8 --generations 6 --games 12 --validation-games 30 --elites 2 --output models/trial.json
node training/benchmark.js --model models/trial.json --split validation --count 30 --csv > weights-comparison.csv
```

With `--objective-version 1` the trainer defaults to `models/best-weights.json` and requires `--overwrite` to replace an existing report. The report records the five weights, seed sets, agent configuration, and generation history. `--model` compares manual and learned weights using the saved agent and objective. Its board score uses the manual weights for both runs, alongside the common fitness score. Use `--agent beam` on the trainer to optimize with lookahead.

To train and compare weights for the browser's default beam search:

```sh
node training/genetic-algorithm.js --objective-version 1 --agent beam --randomiser 14-bag --depth 2 --beam-width 10 --population 6 --generations 5 --games 12 --validation-games 30 --elites 2 --output models/beam-weights.json
node training/benchmark.js --model models/beam-weights.json --split validation --count 30
```

Load the beam-trained weights in Teti with `await startTetrisBot({ model: "./models/beam-weights.json", seed: 467 })`. A report records the training winner, so check its validation results before adopting the weights. The original greedy model is available at `./models/best-weights.json`.

## Neural board evaluator

`models/neural-model.json` contains the trained MLP. It takes 453 features: occupancy of all 40 rows, the current piece, the five preview slots, the held piece and hold availability, target height, and remaining piece budget. Its two ReLU layers have 128 and 64 units, followed by a single linear output. Missing previews are zero-padded.

After a hard refresh, load the model in DevTools. It defaults to scoring each immediate placement. Pass `agent: "beam"` to use the same network inside beam search.

```js
await startTetrisBot({ model: "./models/neural-model.json", seed: 467 });
```

## GA heuristic with a learned correction

The residual model adds `alpha × correction` to the frozen GA heuristic. Greedy and beam search use the combined score and preserve the exact success and failure rules. Beam search scores frontier boards. Use `alpha: 0` to reproduce the GA baseline.

```js
await startTetrisBot({ model: "./models/residual-model.json", seed: 467 });
```

The trainer reuses the imitation model's two hidden layers and initializes the output layer to zero. Rollouts use the existing episode fitness, including its −20 top-out penalty. The first training shard set aligns the median and interquartile range of rollout utility to the GA score distribution. Later rounds and validation reuse that calibration. The MLP learns calibrated rollout utility minus the GA score with Adam and MSE. The trainer divides the residual labels by 50 and inference restores their scale before applying `alpha`. The visible preview stays fixed, and the generator samples its unseen continuation from the remaining 14-bag pieces.

```sh
node training/iterative-training.js --directory residual-training --teacher models/beam-weights.json \
  --initial-count 58 --count 10 --validation-count 12 \
  --validation-offset 30 --selection-offset 42 \
  --candidates 6 --stride 1 --rollouts 3 --horizon 3 --jobs 10
```

The five rounds each save a candidate checkpoint and the selected incumbent. Round one collects states with GA beam. Later rounds collect fresh states with the incumbent, replay a shard from the previous round when the fresh seed set is larger, and update the same network. Training trajectories use 10% exploratory moves, including during rollouts under a learned policy. Each candidate uses three rollouts of up to three moves. Early stopping uses one validation seed range. A separate range selects `alpha` from 0, 0.1, 0.25, 0.5, 0.75, and 1 by exact setups and then mean episode fitness.

Rerun the same command with `--resume` to reuse completed shards and checkpoints after an interruption. Use `--python PATH` to select an interpreter with NumPy installed.

The held-out comparison pairs the manual, GA, imitation, and residual agents on the same 30 previously unused test seeds. Greedy uses `alpha = 0.25`, selected by sweeping the first-round checkpoint on the same validation seeds as beam. The CSV includes setup and top-out outcomes, fitness, pillar geometry, and decision time.

```sh
node training/benchmark.js --model models/residual-model.json \
  --initial-residual models/residual-initial.json --greedy-alpha 0.25 \
  --split test --count 30 --csv
```

The first checkpoint trained on 10,266 states from 58 seeds. The four later rounds collected 7,200 fresh states from 40 more seeds and retained the first checkpoint. On the 12 alpha-selection seeds, residual beam at `alpha = 1` completed one setup with mean fitness 18.21. GA beam completed zero with mean fitness 9.10.

| Agent | Exact setups | Top-outs | Mean fitness | Mean decision time |
|---|---:|---:|---:|---:|
| A Manual greedy | 0/30 | 0/30 | 2.08 | 7.54 ms |
| B GA greedy | 0/30 | 0/30 | 1.77 | 5.82 ms |
| C GA beam | 0/30 | 0/30 | 9.48 | 61.88 ms |
| D Imitation greedy | 0/30 | 1/30 | −84.28 | 6.54 ms |
| E Imitation beam | 1/30 | 1/30 | −63.39 | 71.65 ms |
| F First residual, greedy | 0/30 | 0/30 | 4.11 | 6.91 ms |
| G First residual, beam | 0/30 | 0/30 | 10.31 | 72.65 ms |
| H Residual selected after five rounds, beam | 0/30 | 0/30 | 10.31 | 72.49 ms |

The residual improved mean fitness by 2.33 points with greedy search and 0.83 with beam search on the paired test seeds. Both residual agents completed zero exact setups. The fixed fitness awards coverage of the target rows, so a board can receive full coverage credit with blocks above the target. The benchmark measured decision times across five concurrent processes.

See the per-seed data for pillar heights, imbalance, holes, and center occupancy. [Benchmark CSV](models/residual-test.csv)

## Train the construction evaluator

The construction objective gives a 30-placement budget for solid pillars at least four rows high, with mean pillar heights within two rows. The well can hold up to four supported cells in the bottom two rows. The benchmark also reports a conservative combo-ready metric for exact-height pillars and an empty well.

The heuristic rewards completed pillar rows and filled target cells. It uses a quadratic penalty for center cell height and for the portion of pillar imbalance above two rows. The GA tunes six strategic weights and keeps pillar holes at 30 points each and vertically obstructed center cells at 20 points each. Rollouts use fixed construction utility with separate score ranges for success and top-out. The residual MLP learns the strategic portion of the rollout value. Training calibrates that utility from the first round's training set and caps target magnitude at nine points. The model applies the same smooth nine-point bound during training and play. With equal strategic scores, the largest difference the network can add between moves is 18 points.

```sh
node training/diagnose-placement.js --seed 467 --problem holes
node training/genetic-algorithm.js --agent beam --population 7 --generations 5 --games 14 \
  --elites 3 --mutation-stddev 0.35 --validation-games 16 --validation-offset 54
node training/iterative-training.js --directory construction-training --iterations 3 \
  --initial-count 45 --count 12 --validation-count 12 --validation-offset 70 \
  --selection-offset 82 --candidates 5 --stride 1 --rollouts 3 --horizon 3 --jobs 10
```

The diagnostic JSON reports the immediate feature contributions, raw and weighted neural correction, and the beam continuation for the selected move and a safe center alternative. On seed 467, the original full-strength residual chose a hole on the fifth placement. Its old heuristic scored that move at −32.36 and the center alternative at −55.33. The residual widened the gap to −31.01 versus −61.18.

The GA retained the construction starting weights after they reached 16/16 setups in validation. The residual run collected 6,825 fresh states from 69 seeds and selected round three at `alpha = 1` on a separate 12-seed validation set. Both the updated heuristic and the selected residual finished 11 of those 12 setups. Mean fitness was 140.06 and 140.39 respectively.

Load the construction bot after a hard refresh.

```js
await startTetrisBot({ model: "./models/construction-residual.json", seed: 467 });
```

```sh
node training/benchmark.js --construction-study --model models/construction-residual.json \
  --split test --offset 30 --count 30 --csv
```

All six agents used the construction goal, depth 2, width 10, and the same 30 held-out piece sequences. Damage counts include transient holes and overhangs created during play.

| Beam evaluator | Constructions | Combo-ready | Hole-creating moves | Overhang-creating moves | Center-only moves | Mean fitness |
|---|---:|---:|---:|---:|---:|---:|
| Original manual | 18/30 | 1/30 | 18 | 37 | 33 | 53.46 |
| Original GA | 18/30 | 1/30 | 17 | 39 | 33 | 53.46 |
| Original residual | 22/30 | 1/30 | 22 | 15 | 12 | 88.49 |
| Construction manual | 27/30 | 0/30 | 6 | 2 | 45 | 138.81 |
| Construction GA | 27/30 | 0/30 | 6 | 2 | 45 | 138.81 |
| Construction residual | 28/30 | 0/30 | 6 | 7 | 54 | 143.19 |

The construction residual finished every test episode with zero buried pillar holes and zero center overhang. It created five more temporary overhangs across the 30 games than the construction heuristic. All agents had zero top-outs. [Construction benchmark CSV](models/construction-test.csv)
