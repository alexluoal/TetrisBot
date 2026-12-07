import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { pathToFileURL } from "node:url";
import { AGENT_NAMES } from "../src/bot/agents.js";
import { DEFAULT_WEIGHTS, evaluateBoard, getDefaultWeights } from "../src/bot/evaluator.js";
import { readBotModel, validateAlpha } from "../src/bot/neural-model.js";
import { CONSTRUCTION_OBJECTIVE } from "../src/bot/objective.js";
import { measureTrainingEpisode } from "./fitness.js";
import { runEpisode } from "./run-episode.js";
import { getSeedSplits } from "./seeds.js";

export function* benchmark({ agents, seeds, model, neuralAgent = model?.residualScore ? model.agent : "greedy", alphas, ...options }) {
    const candidates = model?.residualScore
        ? [{ ...model.teacher, agent: neuralAgent, alpha: 0, label: "ga" },
            ...(alphas ?? [model.alpha]).filter(alpha => alpha !== 0).map(alpha => ({
                ...model, agent: neuralAgent, alpha, label: "residual",
            }))]
        : model?.neuralScore
        ? [{ ...model.teacher, label: "teacher" }, { ...model, agent: neuralAgent, label: "neural" }]
        : model
        ? [{ ...model, label: "manual", weights: getDefaultWeights(model.objectiveVersion) }, { ...model, label: "learned" }]
        : agents.map(agent => ({ agent, weights: options.weights }));
    yield* benchmarkCandidates(candidates, seeds, options, Boolean(model));
}

function* benchmarkCandidates(candidates, seeds, options, commonScore) {
    for (const seed of seeds) {
        for (const { label, ...candidate } of candidates) {
            const result = runEpisode({ ...candidate, ...options, seed });
            const { fitness, progress } = measureTrainingEpisode(result);
            yield {
                ...result.metrics,
                weight_set: label ?? "default",
                alpha: candidate.alpha ?? null,
                board_score: commonScore
                    ? evaluateBoard(result.state.board, undefined, result.metrics.target_height, result.metrics.objective_version)
                    : result.metrics.board_score,
                fitness,
                pillar_progress: progress,
            };
        }
    }
}

function* benchmarkConstructionStudy({ seeds, model, legacy, legacyResidual, alphas, ...options }) {
    const teacher = model?.teacher ?? model;
    if (teacher?.objectiveVersion !== CONSTRUCTION_OBJECTIVE || legacy.objectiveVersion === CONSTRUCTION_OBJECTIVE) {
        throw new Error("The construction study requires an updated GA or residual model and legacy weights");
    }
    const candidates = [
        { ...teacher, heuristicVersion: 1, weights: DEFAULT_WEIGHTS, label: "original manual" },
        { ...teacher, heuristicVersion: 1, weights: legacy.weights, label: "original GA" },
    ];
    if (model.residualScore) {
        candidates.push({ ...legacyResidual, agent: teacher.agent, objectiveVersion: CONSTRUCTION_OBJECTIVE,
            heuristicVersion: 1, label: "original residual" });
    }
    candidates.push(
        { ...teacher, weights: getDefaultWeights(CONSTRUCTION_OBJECTIVE), label: "construction manual" },
        { ...teacher, alpha: 0, label: "construction GA" },
    );
    if (model.residualScore) {
        candidates.push({ ...model, label: "construction residual" });
        for (const alpha of alphas ?? []) {
            if (alpha > 0 && alpha !== model.alpha) {
                candidates.push({ ...model, alpha, label: `construction residual α=${alpha}` });
            }
        }
    }
    yield* benchmarkCandidates(candidates, seeds, options, true);
}

function* benchmarkResidualStudy({ seeds, model, initial, imitation, greedyAlpha, ...options }) {
    if (!model.residualScore || !initial.residualScore || !imitation.neuralScore ||
        [initial, imitation].some(candidate => JSON.stringify(candidate.teacher) !== JSON.stringify(model.teacher))) {
        throw new Error("The residual study requires two residual models and an imitation model with the same GA teacher");
    }
    const { teacher } = model;
    yield* benchmarkCandidates([
        { ...teacher, agent: "greedy", weights: DEFAULT_WEIGHTS, label: "A manual greedy" },
        { ...teacher, agent: "greedy", alpha: 0, label: "B GA greedy" },
        { ...teacher, agent: "beam", alpha: 0, label: "C GA beam" },
        { ...imitation, agent: "greedy", label: "D imitation greedy" },
        { ...imitation, agent: "beam", label: "E imitation beam" },
        { ...initial, agent: "greedy", alpha: greedyAlpha ?? initial.alpha, label: "F residual greedy" },
        { ...initial, agent: "beam", label: "G residual beam" },
        { ...model, agent: "beam", label: "H iterative residual beam" },
    ], seeds, options, true);
}

function csvLine(values) {
    return values.map(value => {
        const string = String(value ?? "");
        return /[",\r\n]/.test(string) ? `"${string.replaceAll('"', '""')}"` : string;
    }).join(",");
}

function main() {
    const { values } = parseArgs({ options: {
        agent: { type: "string" },
        split: { type: "string" },
        seed: { type: "string" },
        count: { type: "string" },
        offset: { type: "string", default: "0" },
        height: { type: "string" },
        "max-pieces": { type: "string" },
        depth: { type: "string" },
        "beam-width": { type: "string" },
        randomiser: { type: "string" },
        model: { type: "string" },
        "construction-study": { type: "boolean" },
        "initial-residual": { type: "string" },
        "imitation-model": { type: "string", default: "models/neural-model.json" },
        "greedy-alpha": { type: "string" },
        "neural-agent": { type: "string" },
        alphas: { type: "string" },
        csv: { type: "boolean" },
        help: { type: "boolean" },
    } });

    if (values.help) {
        console.log("Usage: node training/benchmark.js [--agent greedy|random|beam|both|compare | --model PATH] [--neural-agent greedy|beam] [--alphas 0,0.1,0.25,0.5,0.75,1] [--split train|validation|test | --seed N] [--offset N] [--count N] [--height N] [--max-pieces N] [--depth N] [--beam-width N] [--randomiser TYPE] [--csv]");
        console.log("For the eight-agent study, pass --model FINAL --initial-residual INITIAL [--greedy-alpha N] [--imitation-model PATH].");
        console.log("For the construction comparison, pass --model CONSTRUCTION_MODEL --construction-study.");
        return;
    }

    const groups = { both: ["greedy", "random"], compare: ["greedy", "beam"] };
    const agent = values.agent ?? "both";
    if (!Object.hasOwn(groups, agent) && !AGENT_NAMES.includes(agent)) throw new Error("Unknown agent");
    if (values.model !== undefined && values.agent !== undefined) throw new Error("Choose either --agent or --model");
    const loadModel = path => readBotModel(JSON.parse(readFileSync(path, "utf8")));
    const model = values.model === undefined ? undefined : loadModel(values.model);
    const study = values["initial-residual"] !== undefined;
    const constructionStudy = values["construction-study"];
    if (constructionStudy && (!model || study || values["neural-agent"])) {
        throw new Error("The construction study requires --model and uses the saved search agent");
    }
    if (study && (!model?.residualScore || values.alphas || values["neural-agent"])) {
        throw new Error("The residual study requires --model and uses each model's selected alpha");
    }
    if (values["greedy-alpha"] !== undefined && !study) throw new Error("--greedy-alpha requires --initial-residual");
    if (values["neural-agent"] !== undefined && !["greedy", "beam"].includes(values["neural-agent"])) throw new Error("Invalid neural agent");
    const alphas = values.alphas === undefined ? undefined : [...new Set(values.alphas.split(",").map(value => {
        if (!value.trim()) throw new Error("Expected a number in --alphas");
        return Number(value);
    }))];
    if (alphas && !model?.residualScore) throw new Error("Alpha sweeps require a residual model");
    alphas?.forEach(alpha => validateAlpha(alpha, model.correctionLimit));
    if (values.split !== undefined && values.seed !== undefined) throw new Error("Choose either --split or --seed");
    if (values.seed !== undefined && !/^-?\d+$/.test(values.seed)) throw new Error("--seed must be an integer");
    const splits = getSeedSplits();
    const split = values.seed !== undefined ? "custom" : values.split ?? (model ? "validation" : "train");
    if (values.seed === undefined && !Object.hasOwn(splits, split)) throw new Error("Unknown split");
    const seeds = split === "custom" ? [Number(values.seed)] : splits[split];

    const offset = Number(values.offset);
    if (!Number.isSafeInteger(offset) || offset < 0 || offset >= seeds.length) throw new Error("Invalid seed offset");
    const remaining = seeds.length - offset;
    const count = values.count === undefined ? (values.split ? remaining : Math.min(10, remaining)) : Number(values.count);
    if (!Number.isInteger(count) || count < 1 || count > remaining) {
        throw new Error(`--count must be between 1 and ${remaining}`);
    }

    const agents = groups[agent] ?? [agent];
    const totals = new Map();
    const number = key => values[key] === undefined ? undefined : Number(values[key]);
    let headerPrinted = false;
    const options = {
        seeds: seeds.slice(offset, offset + count), model,
        targetHeight: number("height") ?? model?.targetHeight,
        maxPieces: number("max-pieces") ?? model?.maxPieces,
        depth: number("depth") ?? model?.depth,
        beamWidth: number("beam-width") ?? model?.beamWidth,
        randomiser: values.randomiser ?? model?.randomiser,
    };
    const greedyAlpha = values["greedy-alpha"] === undefined ? undefined : Number(values["greedy-alpha"]);
    if (greedyAlpha !== undefined) validateAlpha(greedyAlpha);
    const rows = constructionStudy
        ? benchmarkConstructionStudy({ ...options, alphas, legacy: loadModel("models/beam-weights.json"),
            legacyResidual: model.residualScore ? loadModel("models/residual-model.json") : undefined })
        : study
        ? benchmarkResidualStudy({ ...options, initial: loadModel(values["initial-residual"]),
            imitation: loadModel(values["imitation-model"]), greedyAlpha })
        : benchmark({ ...options, agents, neuralAgent: values["neural-agent"], alphas });
    for (const result of rows) {
        const row = { split, ...result };
        if (values.csv) {
            if (!headerPrinted) console.log(csvLine(Object.keys(row)));
            headerPrinted = true;
            console.log(csvLine(Object.values(row)));
        }
        const label = study || constructionStudy ? result.weight_set : model?.residualScore ? `${result.agent} α=${result.alpha}`
            : model ? `${result.agent} ${result.weight_set}` : result.agent;
        if (!totals.has(label)) totals.set(label, { randomiser: result.randomiser, success: 0, comboReady: 0,
            topOut: 0, score: 0, fitness: 0, decisionMs: 0, objective: result.objective_version });
        const total = totals.get(label);
        total.success += result.success;
        total.comboReady += result.combo_ready;
        total.topOut += result.top_out;
        total.score += result.board_score;
        total.fitness += result.fitness;
        total.decisionMs += result.mean_decision_ms ?? 0;
    }

    const printSummary = values.csv ? console.error : console.log;
    for (const [label, total] of totals) {
        const successRate = (100 * total.success / count).toFixed(1);
        const combo = total.objective === CONSTRUCTION_OBJECTIVE ? `, ${total.comboReady}/${count} combo-ready` : "";
        printSummary(`${label} (${split}, ${total.randomiser}): ${total.success}/${count} setups (${successRate}%)${combo}, ${total.topOut}/${count} top-outs, mean fitness ${(total.fitness / count).toFixed(2)}, mean board score ${(total.score / count).toFixed(2)}, mean decision time ${(total.decisionMs / count).toFixed(2)} ms`);
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        main();
    } catch (error) {
        console.error(error.message);
        process.exitCode = 1;
    }
}
