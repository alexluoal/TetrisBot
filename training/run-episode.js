import { performance } from "node:perf_hooks";
import { createAgent } from "../src/bot/agents.js";
import { DEFAULT_BEAM_WIDTH, DEFAULT_SEARCH_DEPTH } from "../src/bot/beam-search.js";
import { DEFAULT_TARGET_HEIGHT, getPillarHeights, inspectConstruction } from "../src/bot/board-features.js";
import { evaluateBoard } from "../src/bot/evaluator.js";
import { DEFAULT_MAX_PIECES, getEpisodeStatus, isComboReady, isConstructionSuccess } from "../src/bot/objective.js";
import { createTrainingEnvironment } from "./environment.js";
import { validateAlpha } from "../src/bot/neural-model.js";

export function runEpisode({ agent = "greedy", targetHeight = DEFAULT_TARGET_HEIGHT,
    maxPieces = DEFAULT_MAX_PIECES, weights, depth = DEFAULT_SEARCH_DEPTH,
    beamWidth = DEFAULT_BEAM_WIDTH, neuralScore, residualScore, alpha = 1, correctionLimit,
    objectiveVersion = 1, heuristicVersion = objectiveVersion, enumeratePlacements, ...gameOptions } = {}) {
    if (residualScore) validateAlpha(alpha, correctionLimit);
    const environment = createTrainingEnvironment(gameOptions);
    const objective = { targetHeight, maxPieces, objectiveVersion };
    let state = environment.observe();

    const choosePlacement = typeof agent === "function"
        ? agent
        : createAgent(agent, state.seed, { ...objective, weights, depth, beamWidth, neuralScore, residualScore, alpha,
            correctionLimit, heuristicVersion, enumeratePlacements });

    let construction = inspectConstruction(state.board, targetHeight);
    let status = getEpisodeStatus(state, objective, construction);
    let decisionTimeMs = 0;
    let decisions = 0;
    let holeCreatingMoves = 0;
    let overhangCreatingMoves = 0;
    let peakImbalance = 0;
    let centerMoves = 0;
    while (status === "in_progress") {
        const start = performance.now();
        const placement = choosePlacement(state);
        decisionTimeMs += performance.now() - start;
        decisions++;
        if (!placement) {
            status = "no_placements";
            break;
        }
        state = environment.step(placement);
        const next = inspectConstruction(state.board, targetHeight);
        holeCreatingMoves += Number(next.holes > construction.holes);
        overhangCreatingMoves += Number(next.overhang > construction.overhang);
        peakImbalance = Math.max(peakImbalance, next.balance);
        centerMoves += Number(placement.cells.every(([x]) => x >= 3 && x <= 6));
        construction = next;
        status = getEpisodeStatus(state, objective, construction);
    }

    const { balance, roughness, holes, center, overhang, centerWeighted, completedHeight } = construction;
    const heights = getPillarHeights(state.board);
    const metrics = {
        agent: typeof agent === "string" ? agent : agent.name || "custom",
        seed: state.seed,
        randomiser: state.rules.randomiser,
        target_height: targetHeight,
        objective_version: objectiveVersion,
        heuristic_version: heuristicVersion,
        max_pieces: maxPieces,
        search_depth: agent === "beam" ? depth : agent === "greedy" ? 1 : null,
        beam_width: agent === "beam" ? beamWidth : null,
        status,
        end_reason: state.endReason,
        success: Number(status === "success"),
        construction_success: Number(!state.ended && isConstructionSuccess(construction, targetHeight)),
        combo_ready: Number(!state.ended && isComboReady(construction, targetHeight)),
        top_out: Number(status === "game_over"),
        pieces_placed: state.stats.pieces,
        pieces_to_complete: status === "success" ? state.stats.pieces : null,
        lines_cleared: state.stats.lines,
        left_pillar_height: heights.left,
        right_pillar_height: heights.right,
        pillar_imbalance: balance,
        pillar_roughness: roughness,
        pillar_holes: holes,
        center_cells: center,
        center_weighted: centerWeighted,
        center_overhang: overhang,
        completed_pillar_height: completedHeight,
        hole_creating_moves: holeCreatingMoves,
        overhang_creating_moves: overhangCreatingMoves,
        peak_pillar_imbalance: peakImbalance,
        center_only_moves: centerMoves,
        board_score: evaluateBoard(state.board, weights, targetHeight, heuristicVersion),
        mean_decision_ms: decisions ? decisionTimeMs / decisions : null,
    };
    return { metrics, state, construction };
}
