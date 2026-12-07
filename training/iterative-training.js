import { existsSync, linkSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { join } from "node:path";
import { spawn } from "node:child_process";
import { parseArgs } from "node:util";
import { SEED_SPLITS } from "./seeds.js";

function run(command, args) {
    return new Promise((resolve, reject) => {
        const child = spawn(command, args, { stdio: "inherit" });
        child.once("error", reject);
        child.once("exit", status => {
            if (status === 0) resolve();
            else reject(new Error(`Training step failed: ${args.join(" ")}`));
        });
    });
}

async function writeResult(command, args, path, resume) {
    if (resume && existsSync(path)) return;
    const partial = `${path}.${randomUUID()}.partial`;
    try {
        await run(command, [...args, "--output", partial]);
        linkSync(partial, path);
    } finally {
        if (existsSync(partial)) unlinkSync(partial);
    }
}

async function collect({ directory, split, count, offset, jobs, targets, resume }) {
    const workers = Math.min(jobs, count);
    const shards = Array.from({ length: workers }, (_, i) => {
        const start = Math.floor(i * count / workers);
        return {
            path: join(directory, `${split}-${i}.jsonl`),
            offset: offset + start,
            count: Math.floor((i + 1) * count / workers) - start,
        };
    });
    const results = await Promise.allSettled(shards.map(shard => writeResult(process.execPath, [
        "training/generate-residual-data.js", "--split", split, "--count", String(shard.count),
        "--offset", String(shard.offset), ...targets,
    ], shard.path, resume)));
    const failure = results.find(result => result.status === "rejected");
    if (failure) throw failure.reason;
    return shards;
}

async function main() {
    const { values } = parseArgs({ options: {
        directory: { type: "string", default: "residual-training" },
        teacher: { type: "string", default: "models/construction-weights.json" },
        resume: { type: "boolean" },
        iterations: { type: "string", default: "5" },
        count: { type: "string", default: "6" },
        "initial-count": { type: "string" },
        "validation-count": { type: "string", default: "6" },
        "validation-offset": { type: "string", default: "0" },
        "selection-offset": { type: "string" },
        horizon: { type: "string", default: "3" },
        candidates: { type: "string", default: "3" },
        stride: { type: "string", default: "3" },
        rollouts: { type: "string", default: "3" },
        jobs: { type: "string", default: "1" },
        python: { type: "string", default: "python3" },
    } });
    values["initial-count"] ??= values.count;
    values["selection-offset"] ??= String(Number(values["validation-offset"]) + Number(values["validation-count"]));
    for (const key of ["iterations", "count", "initial-count", "validation-count", "validation-offset",
        "selection-offset", "horizon", "candidates", "stride", "rollouts", "jobs"]) {
        const minimum = key.endsWith("-offset") ? 0 : 1;
        const number = Number(values[key]);
        if (!Number.isSafeInteger(number) || number < minimum) throw new Error(`Invalid ${key}`);
        values[key] = number;
    }
    const validationCount = values["validation-count"];
    const validationOffset = values["validation-offset"];
    const selectionOffset = values["selection-offset"];
    if (values["initial-count"] + (values.iterations - 1) * values.count > SEED_SPLITS.train ||
        Math.max(validationOffset, selectionOffset) + validationCount > SEED_SPLITS.validation ||
        Math.abs(validationOffset - selectionOffset) < validationCount) {
        throw new Error("Training, regression validation, and alpha selection require distinct seed ranges");
    }
    mkdirSync(values.directory, { recursive: values.resume });
    const { directory: root, python, resume, iterations, ...recipe } = values;
    const recipePath = join(root, "recipe.json");
    const recipeJson = JSON.stringify(Object.fromEntries(Object.entries(recipe).sort())) + "\n";
    if (resume && existsSync(recipePath)) {
        if (readFileSync(recipePath, "utf8") !== recipeJson) throw new Error("Resume requires the original data and selection settings");
    } else {
        writeFileSync(recipePath, recipeJson, { flag: "wx" });
    }
    const node = process.execPath;
    let incumbent;
    let replay;
    let offset = 0;
    for (let iteration = 0; iteration < iterations; iteration++) {
        const directory = join(root, `round-${iteration + 1}`);
        mkdirSync(directory, { recursive: resume });
        const checkpoint = join(directory, "checkpoint.json");
        const selected = join(directory, "selected.json");
        const previous = incumbent && JSON.parse(readFileSync(incumbent, "utf8"));
        const policy = previous?.alpha > 0 ? ["--policy", incumbent, "--alpha", String(previous.alpha)] : [];
        const targets = ["--teacher", values.teacher, "--horizon", String(values.horizon), "--candidates", String(values.candidates),
            "--stride", String(values.stride), "--rollouts", String(values.rollouts), ...policy];
        const count = iteration === 0 ? values["initial-count"] : values.count;
        const train = await collect({ directory, split: "train", count, offset, jobs: values.jobs, targets, resume });
        const validation = await collect({ directory, split: "validation", count: validationCount, offset: validationOffset,
            jobs: values.jobs, targets, resume });
        const trainingPaths = train.map(shard => shard.path);
        // Replay one earlier shard if the fresh seed set is larger.
        if (replay?.count < count) trainingPaths.push(replay.path);
        await writeResult(python, ["training/train-model.py", "--train", ...trainingPaths,
            "--validation", ...validation.map(shard => shard.path),
            "--initialize", incumbent ?? "models/neural-model.json", "--epochs", "50", "--patience", "5"], checkpoint, resume);
        await writeResult(node, ["training/select-residual.js", "--model", checkpoint,
            "--count", String(validationCount), "--offset", String(selectionOffset), "--jobs", String(values.jobs),
            ...(incumbent ? ["--incumbent", incumbent] : [])], selected, resume);
        incumbent = selected;
        replay = train[0];
        offset += count;
    }
    console.log(`Selected checkpoint: ${incumbent}`);
}

main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
});
