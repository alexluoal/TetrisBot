import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { readBotModel } from "../src/bot/neural-model.js";
import { CONSTRUCTION_OBJECTIVE } from "../src/bot/objective.js";
import { benchmark } from "./benchmark.js";
import { getSeedSplits } from "./seeds.js";

const ALPHAS = [0, 0.1, 0.25, 0.5, 0.75, 1];

function runTrials(path, seeds, agent) {
    const model = readBotModel(JSON.parse(readFileSync(path, "utf8")));
    if (!model.residualScore) throw new Error("Expected a residual checkpoint");
    return Array.from(benchmark({ seeds, model, alphas: ALPHAS, neuralAgent: agent }));
}

function summarizeTrials(rows, count) {
    const totals = new Map();
    for (const row of rows) {
        if (!totals.has(row.alpha)) totals.set(row.alpha, { alpha: row.alpha, fitness: 0, successes: 0, topOuts: 0,
            ...(row.objective_version === CONSTRUCTION_OBJECTIVE
                ? { comboReady: 0, meanHoleMoves: 0, meanOverhangMoves: 0, meanCenterMoves: 0 } : {}) });
        const trial = totals.get(row.alpha);
        trial.fitness += row.fitness / count;
        trial.successes += row.success;
        trial.topOuts += row.top_out;
        if (row.objective_version === CONSTRUCTION_OBJECTIVE) {
            trial.comboReady += row.combo_ready;
            trial.meanHoleMoves += row.hole_creating_moves / count;
            trial.meanOverhangMoves += row.overhang_creating_moves / count;
            trial.meanCenterMoves += row.center_only_moves / count;
        }
    }
    return [...totals.values()];
}

async function runTrialShards(path, seeds, agent, jobs) {
    if (jobs === 1) return runTrials(path, seeds, agent);
    const shards = Array.from({ length: jobs }, (_, index) =>
        seeds.slice(Math.floor(index * seeds.length / jobs), Math.floor((index + 1) * seeds.length / jobs)));
    const rows = await Promise.all(shards.map(seeds => new Promise((resolve, reject) => {
        const worker = new Worker(new URL(import.meta.url), { workerData: { path, seeds, agent } });
        worker.once("message", resolve);
        worker.once("error", reject);
        worker.once("exit", code => {
            if (code !== 0) reject(new Error(`Validation worker exited with status ${code}`));
        });
    })));
    return rows.flat();
}

async function main() {
    const { values } = parseArgs({ options: {
        model: { type: "string" },
        output: { type: "string" },
        count: { type: "string", default: "6" },
        offset: { type: "string", default: "0" },
        jobs: { type: "string", default: "1" },
        agent: { type: "string", default: "beam" },
        incumbent: { type: "string" },
    } });
    if (!values.model || !values.output) throw new Error("Specify --model and --output");
    if (existsSync(values.output)) throw new Error(`Output already exists: ${values.output}`);
    if (!["beam", "greedy"].includes(values.agent)) throw new Error("Use --agent beam or greedy");
    const report = JSON.parse(readFileSync(values.model, "utf8"));
    const split = getSeedSplits().validation;
    const count = Number(values.count);
    const offset = Number(values.offset);
    if (!Number.isSafeInteger(count) || !Number.isSafeInteger(offset) ||
        count < 1 || offset < 0 || offset + count > split.length) throw new Error("Invalid validation seed range");
    const jobs = Number(values.jobs);
    if (!Number.isSafeInteger(jobs) || jobs < 1) throw new Error("Invalid worker count");
    const seeds = split.slice(offset, offset + count);
    const incumbent = values.incumbent && JSON.parse(readFileSync(values.incumbent, "utf8"));
    const existing = incumbent?.selection;
    if (incumbent && (existing?.agent !== values.agent || JSON.stringify(existing.seeds) !== JSON.stringify(seeds) ||
        JSON.stringify(incumbent.teacher) !== JSON.stringify(report.teacher))) {
        throw new Error("Incumbent must have the same validation seeds, agent and teacher");
    }
    const sameNetwork = incumbent && report.residualScale === incumbent.residualScale &&
        report.correctionLimit === incumbent.correctionLimit &&
        JSON.stringify(report.layers) === JSON.stringify(incumbent.layers) &&
        existing.trials.map(trial => trial.alpha).join() === ALPHAS.join();
    if (!readBotModel(report).residualScore) throw new Error("Expected a residual checkpoint");
    console.log(sameNetwork ? "Reusing the alpha sweep for the unchanged network" : `Selecting alpha on ${count} validation seeds`);
    const trials = sameNetwork ? existing.trials
        : summarizeTrials(await runTrialShards(values.model, seeds, values.agent, Math.min(count, jobs)), count);
    const compare = (a, b) => b.successes - a.successes || b.fitness - a.fitness || a.alpha - b.alpha;
    const selected = trials.toSorted(compare)[0];
    report.alpha = selected.alpha;
    report.agent = values.agent;
    report.selection = { agent: values.agent, seeds, trials, selectedAlpha: selected.alpha };
    let output = report;
    if (incumbent) {
        const previous = existing.trials.find(trial => trial.alpha === incumbent.alpha);
        if (!previous) throw new Error("Incumbent is missing its selected validation trial");
        if (compare(previous, selected) <= 0) {
            output = { ...incumbent, lastChallenger: report.selection };
        }
    }
    writeFileSync(values.output, JSON.stringify(output) + "\n", { flag: "wx" });
    console.table(trials);
    console.log(`Selected alpha ${output.alpha}${output !== report ? " (incumbent)" : ""}`);
}

if (isMainThread) {
    main().catch(error => {
        console.error(error.message);
        process.exitCode = 1;
    });
} else {
    const { path, seeds, agent } = workerData;
    parentPort.postMessage(runTrials(path, seeds, agent));
}
