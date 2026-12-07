import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { DEFAULT_TARGET_HEIGHT, validateTargetHeight } from "../src/bot/board-features.js";
import { getDefaultWeights, STRUCTURAL_WEIGHTS } from "../src/bot/evaluator.js";
import { CONSTRUCTION_OBJECTIVE, DEFAULT_MAX_PIECES, validateObjectiveVersion } from "../src/bot/objective.js";
import { DEFAULT_BEAM_WIDTH, DEFAULT_SEARCH_DEPTH } from "../src/bot/beam-search.js";
import { DEFAULT_PLACEMENT_RANDOMISER, RNG, validateRandomiser } from "../src/mechanics/piece-bag.js";
import { measureTrainingEpisode } from "./fitness.js";
import { runEpisode } from "./run-episode.js";
import { getSeedSplits } from "./seeds.js";

export function evaluateWeights(weights, seeds, episodeOptions) {
    if (seeds.length === 0) throw new RangeError("At least one evaluation seed is required");
    let fitness = 0;
    let progress = 0;
    let successes = 0;
    let topOuts = 0;
    for (const seed of seeds) {
        const result = measureTrainingEpisode(runEpisode({ ...episodeOptions, seed, weights }));
        fitness += result.fitness;
        progress += result.progress;
        successes += result.success;
        topOuts += result.topOut;
    }
    return { fitness: fitness / seeds.length, progress: progress / seeds.length, successes, topOuts, games: seeds.length };
}

function requireInteger(name, value, min, max = Number.MAX_SAFE_INTEGER) {
    if (!Number.isSafeInteger(value) || value < min || value > max) {
        throw new RangeError(`${name} must be an integer from ${min} to ${max}`);
    }
}

function selectParent(population, rng) {
    // Tournament selection retains pressure even when every fitness score is negative.
    let best = rng.pick(population);
    for (let i = 0; i < 2; i++) {
        const candidate = rng.pick(population);
        if (candidate.fitness > best.fitness) best = candidate;
    }
    return best.weights;
}

function breed(a, b, rng, mutationRate, mutationStdDev, defaults, construction) {
    return Object.fromEntries(Object.entries(defaults).map(([feature, defaultWeight]) => {
        if (construction && Object.hasOwn(STRUCTURAL_WEIGHTS, feature)) return [feature, defaultWeight];
        let weight = rng.nextFloat() < 0.5 ? a[feature] : b[feature];
        if (rng.nextFloat() < mutationRate) {
            const gaussian = Math.sqrt(-2 * Math.log(1 - rng.nextFloat())) * Math.cos(2 * Math.PI * rng.nextFloat());
            weight = Math.max(0, weight + gaussian * mutationStdDev * (construction ? defaultWeight : 1));
        }
        return [feature, weight];
    }));
}

export function trainHeuristic({ populationSize = 10, generations = 10, games = 10, validationGames = 20,
    eliteCount = 3, mutationRate = 0.2, mutationStdDev = 0.5, gaSeed = 467,
    agent = "greedy", targetHeight = DEFAULT_TARGET_HEIGHT, maxPieces = DEFAULT_MAX_PIECES,
    depth = DEFAULT_SEARCH_DEPTH, beamWidth = DEFAULT_BEAM_WIDTH,
    randomiser = DEFAULT_PLACEMENT_RANDOMISER, objectiveVersion = 1, validationOffset = 0, onGeneration = () => {} } = {}) {
    if (agent !== "greedy" && agent !== "beam") throw new RangeError('Training agent must be "greedy" or "beam"');
    validateRandomiser(randomiser);
    validateTargetHeight(targetHeight);
    validateObjectiveVersion(objectiveVersion);
    requireInteger("maxPieces", maxPieces, 1);
    requireInteger("depth", depth, 1);
    requireInteger("beamWidth", beamWidth, 1);
    requireInteger("gaSeed", gaSeed, 1);
    requireInteger("populationSize", populationSize, 2);
    requireInteger("generations", generations, 1);
    requireInteger("eliteCount", eliteCount, 1, populationSize - 1);
    if (!Number.isFinite(mutationRate) || mutationRate < 0 || mutationRate > 1) {
        throw new RangeError("mutationRate must be between 0 and 1");
    }
    if (!Number.isFinite(mutationStdDev) || mutationStdDev < 0) {
        throw new RangeError("mutationStdDev must be finite and nonnegative");
    }

    const splits = getSeedSplits();
    requireInteger("games", games, 1, splits.train.length);
    requireInteger("validationGames", validationGames, 1, splits.validation.length);
    requireInteger("validationOffset", validationOffset, 0, splits.validation.length - validationGames);
    const trainSeeds = splits.train.slice(0, games);
    const validationSeeds = splits.validation.slice(validationOffset, validationOffset + validationGames);
    const episodeOptions = { agent, targetHeight, maxPieces, depth, beamWidth, randomiser, objectiveVersion };
    const construction = objectiveVersion === CONSTRUCTION_OBJECTIVE;
    const defaults = getDefaultWeights(objectiveVersion);
    const rng = new RNG(gaSeed);
    const cache = new Map();
    const history = [];
    let population = [{ ...defaults }];
    while (population.length < populationSize) {
        population.push(Object.fromEntries(Object.entries(defaults).map(([feature, weight]) => {
            if (construction && Object.hasOwn(STRUCTURAL_WEIGHTS, feature)) return [feature, weight];
            return [feature, construction ? weight * (0.25 + 1.5 * rng.nextFloat()) : rng.nextFloat() * 20];
        })));
    }

    const evaluate = weights => {
        const key = JSON.stringify(weights);
        if (!cache.has(key)) cache.set(key, evaluateWeights(weights, trainSeeds, episodeOptions));
        return cache.get(key);
    };
    const baseline = evaluate(defaults);
    let ranked;
    const compare = (a, b) => (construction ? b.successes - a.successes : 0) || b.fitness - a.fitness;
    for (let generation = 1; generation <= generations; generation++) {
        ranked = population.map(weights => ({ weights, ...evaluate(weights) })).sort(compare);
        const winner = ranked[0];
        const report = {
            generation,
            bestFitness: winner.fitness,
            meanFitness: ranked.reduce((sum, member) => sum + member.fitness, 0) / populationSize,
            successes: winner.successes,
            uniqueEvaluated: cache.size,
        };
        history.push(report);
        onGeneration({ ...report });

        if (generation === generations) break;
        population = ranked.slice(0, eliteCount).map(member => member.weights);
        while (population.length < populationSize) {
            population.push(breed(selectParent(ranked, rng), selectParent(ranked, rng), rng, mutationRate, mutationStdDev,
                defaults, construction));
        }
    }

    let winner = ranked[0];
    const manualValidation = evaluateWeights(defaults, validationSeeds, episodeOptions);
    let learnedValidation;
    let selection;
    if (construction) {
        const finalists = new Map([[JSON.stringify(defaults), { weights: defaults, training: baseline, validation: manualValidation }]]);
        for (const { weights, ...training } of ranked.slice(0, eliteCount)) {
            const key = JSON.stringify(weights);
            if (finalists.has(key)) continue;
            finalists.set(key, { weights, training, validation: evaluateWeights(weights, validationSeeds, episodeOptions) });
        }
        const trials = [...finalists.values()];
        const chosen = trials.toSorted((a, b) => compare(a.validation, b.validation))[0];
        winner = { weights: chosen.weights, ...chosen.training };
        learnedValidation = chosen.validation;
        selection = { trials, selected: trials.indexOf(chosen) };
    } else {
        learnedValidation = evaluateWeights(winner.weights, validationSeeds, episodeOptions);
    }
    const { weights, ...training } = winner;
    return {
        version: 1,
        weights,
        config: { ...episodeOptions, populationSize, generations, games, validationGames, validationOffset,
            eliteCount, mutationRate, mutationStdDev, gaSeed },
        training: { seeds: trainSeeds, manual: baseline, learned: training },
        validation: {
            seeds: validationSeeds,
            manual: manualValidation,
            learned: learnedValidation,
        },
        ...(selection ? { selection } : {}),
        history,
    };
}

function main() {
    const { values } = parseArgs({ options: {
        population: { type: "string" },
        generations: { type: "string" },
        games: { type: "string" },
        "validation-games": { type: "string" },
        "validation-offset": { type: "string" },
        "objective-version": { type: "string" },
        elites: { type: "string" },
        "mutation-rate": { type: "string" },
        "mutation-stddev": { type: "string" },
        seed: { type: "string" },
        agent: { type: "string" },
        height: { type: "string" },
        "max-pieces": { type: "string" },
        depth: { type: "string" },
        "beam-width": { type: "string" },
        randomiser: { type: "string" },
        output: { type: "string" },
        overwrite: { type: "boolean" },
        help: { type: "boolean" },
    } });
    if (values.help) {
        console.log("Usage: node training/genetic-algorithm.js [--population N] [--generations N] [--games N] [--validation-games N] [--validation-offset N] [--objective-version 1|2] [--elites N] [--mutation-rate P] [--mutation-stddev N] [--seed N] [--agent greedy|beam] [--height N] [--max-pieces N] [--depth N] [--beam-width N] [--randomiser TYPE] [--output PATH] [--overwrite]");
        return;
    }
    const number = key => values[key] === undefined ? undefined : Number(values[key]);
    const objectiveVersion = number("objective-version") ?? CONSTRUCTION_OBJECTIVE;
    values.output ??= objectiveVersion === CONSTRUCTION_OBJECTIVE ? "models/construction-weights.json" : "models/best-weights.json";
    if (!values.overwrite && existsSync(values.output)) {
        throw new Error(`Output already exists: ${values.output}. Choose another --output or use --overwrite.`);
    }
    const result = trainHeuristic({
        populationSize: number("population"), generations: number("generations"), games: number("games"),
        validationGames: number("validation-games"), eliteCount: number("elites"),
        mutationRate: number("mutation-rate"), mutationStdDev: number("mutation-stddev"), gaSeed: number("seed"),
        agent: values.agent, targetHeight: number("height"), maxPieces: number("max-pieces"),
        depth: number("depth"), beamWidth: number("beam-width"), randomiser: values.randomiser,
        objectiveVersion, validationOffset: number("validation-offset"),
        onGeneration({ generation, bestFitness, meanFitness, successes }) {
            console.log(`Generation ${generation}: best ${bestFitness.toFixed(2)}, mean ${meanFitness.toFixed(2)}, ${successes} successful setups for the leader`);
        },
    });
    mkdirSync(dirname(values.output), { recursive: true });
    writeFileSync(values.output, JSON.stringify(result, null, 2) + "\n", { flag: values.overwrite ? "w" : "wx" });
    for (const [name, metrics] of Object.entries(result.validation).filter(([name]) => name !== "seeds")) {
        console.log(`Validation ${name}: fitness ${metrics.fitness.toFixed(2)}, ${metrics.successes}/${metrics.games} setups, ${metrics.topOuts}/${metrics.games} top-outs`);
    }
    console.log(`Saved ${values.output}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        main();
    } catch (error) {
        console.error(error.message);
        process.exitCode = 1;
    }
}
