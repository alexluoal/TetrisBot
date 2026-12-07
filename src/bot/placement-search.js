import { PIECES } from "../data/pieces.js";
import { cellsFit, findRotation, hardDropDistance, pieceCells, shiftedCells, spawnPose } from "../mechanics/piece-rules.js";

const pieces = new Map(PIECES.map(piece => [piece.name, piece]));
const translations = { left: [-1, 0], right: [1, 0], down: [0, -1] };
const rotations = { rotateCW: 1, rotateCCW: -1, rotate180: 2 };
const movementActions = [...Object.keys(translations), ...Object.keys(rotations)];

export function getSpawnPose(name, kickTable) {
    return pieces.has(name) ? spawnPose(pieces.get(name), kickTable) : null;
}

export function createPlacementMovement(board, kickTable) {
    const occupied = (x, y) => board[y][x] !== null;

    function fits(pose) {
        return cellsFit(pose.coords, occupied);
    }

    function shift(pose, dx, dy) {
        return {
            ...pose,
            location: [pose.location[0] + dx, pose.location[1] + dy],
            coords: shiftedCells(pose.coords, dx, dy),
        };
    }

    function move(pose, action) {
        if (action === "hardDrop") return shift(pose, 0, -hardDropDistance(pose.coords, occupied));
        if (Object.hasOwn(translations, action)) {
            const candidate = shift(pose, ...translations[action]);
            return fits(candidate) ? candidate : null;
        }
        if (!Object.hasOwn(rotations, action)) return null;

        const rotated = findRotation(pieces.get(pose.name), pose.location, pose.rotation,
            rotations[action], kickTable, occupied);
        if (!rotated) return null;

        const [dx, dy] = rotated.offset;
        return {
            name: pose.name,
            rotation: rotated.rotation,
            location: [pose.location[0] + dx, pose.location[1] + dy],
            coords: rotated.coords,
        };
    }

    return { fits, move };
}

export function getPlacementStart(state, useHold) {
    if (state.ended || !state.current || state.phase === "clearing" || state.phase === "spawning") return null;
    const { current, hold, next, rules } = state;
    if (useHold) {
        if (!state.canHold || !rules.allowHold) return null;
        return {
            pose: getSpawnPose(hold ?? next[0], rules.kickTable),
            hold: current.name,
            next: hold === null ? next.slice(1) : [...next],
        };
    }

    const piece = pieces.get(current.name);
    if (!piece) return null;
    const pose = { ...current, coords: pieceCells(piece, current.rotation, current.location) };
    return { pose, hold, next: [...next] };
}

function poseKey({ rotation, location }) {
    return `${rotation}:${location.join(",")}`;
}

export function cellsKey(cells) {
    return cells.map(cell => cell.join(",")).sort().join(";");
}

function actionsFor(node, useHold) {
    const actions = [];
    while (node.parent) {
        actions.push(node.action);
        node = node.parent;
    }
    if (useHold) actions.push("hold");
    return actions.reverse().concat("hardDrop");
}

export function getReachablePlacements(state) {
    if (!state.rules.placementMode) throw new Error("Call resetPlacementGame() before searching for placements");
    const movement = createPlacementMovement(state.board, state.rules.kickTable);
    const placements = [];

    // Hold and no-hold can produce identical cells while changing the queue differently.
    for (const useHold of [false, true]) {
        const start = getPlacementStart(state, useHold);
        if (!start?.pose || !movement.fits(start.pose)) continue;

        const queue = [{ pose: start.pose, parent: null }];
        const visited = new Set([poseKey(start.pose)]);
        const landings = new Set();
        for (let i = 0; i < queue.length; i++) {
            const node = queue[i];
            const landing = movement.move(node.pose, "hardDrop");
            const key = cellsKey(landing.coords);
            if (!landings.has(key)) {
                landings.add(key);
                placements.push({
                    piece: landing.name,
                    rotation: landing.rotation,
                    location: landing.location,
                    cells: landing.coords,
                    useHold,
                    actions: actionsFor(node, useHold),
                });
            }

            for (const action of movementActions) {
                const pose = movement.move(node.pose, action);
                if (!pose || visited.has(poseKey(pose))) continue;
                visited.add(poseKey(pose));
                queue.push({ pose, action, parent: node });
            }
        }
    }
    return placements;
}

// Revalidate a selected placement against the supplied snapshot before using its path.
export function tracePlacement(state, placement) {
    const { useHold, actions } = placement;
    const start = getPlacementStart(state, useHold);
    const movement = createPlacementMovement(state.board, state.rules.kickTable);
    if (!start?.pose || !movement.fits(start.pose) || actions.at(-1) !== "hardDrop" ||
        (actions[0] === "hold") !== useHold) {
        throw new Error("Placement cannot start from this game state");
    }

    let pose = start.pose;
    const steps = actions.map((action, index) => {
        if (useHold && index === 0) return { action, pose };
        if (action === "hardDrop" && index !== actions.length - 1) throw new Error("Hard drop must be last");
        pose = movement.move(pose, action);
        if (!pose) throw new Error(`Placement action is no longer legal: ${action}`);
        return { action, pose };
    });

    if (pose.name !== placement.piece || poseKey(pose) !== poseKey(placement) ||
        cellsKey(pose.coords) !== cellsKey(placement.cells)) {
        throw new Error("Placement path does not reach its declared target");
    }
    return { ...start, pose, steps };
}
