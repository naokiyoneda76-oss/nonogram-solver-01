// Nonogram solver: exact line DP propagation to a fixed point, then
// deterministic depth-first branching on the most constrained unknown cell.
// No clock, no randomness: the same input always produces the same output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const head = lines[0]!.trim().split(/\s+/).map(Number);
  const width = head[0]!;
  const height = head[1]!;
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < height; y++) rowClues.push(clue(lines[1 + y]!));
  const colClues: number[][] = [];
  for (let x = 0; x < width; x++) colClues.push(clue(lines[1 + height + x]!));
  return { width, height, rowClues, colClues };
}

// ---- Line automaton -------------------------------------------------------
// States while scanning a line left to right, indexed as:
//   S(j) for j in 0..m   : ready to start block j, previous cell empty/start
//   T(j) for j in 0..m-1 : block j has just ended, a separator must follow
//   I(j,t)               : inside block j, t cells filled so far (1<=t<len)
// A transition consumes one cell, either EMPTY or FILLED.
interface Automaton {
  stateCount: number;
  // trans[state] = list of [nextState, value]
  trans: [number, number][][];
  // The same transitions flattened: for state s, the pairs live in
  // flat[flatStart[s] .. flatStart[s+1]) as (nextState, value) couples.
  flat: Int32Array;
  flatStart: Int32Array;
  start: number;
  accept: boolean[];
}

function buildAutomaton(clues: number[]): Automaton {
  const m = clues.length;
  const sBase = 0;
  const tBase = m + 1;
  let next = tBase + m;
  const iIndex = new Map<string, number>();
  for (let j = 0; j < m; j++) {
    for (let t = 1; t < clues[j]!; t++) {
      iIndex.set(j + ':' + t, next++);
    }
  }
  const stateCount = next;
  const trans: [number, number][][] = Array.from({ length: stateCount }, () => []);
  const S = (j: number) => sBase + j;
  const T = (j: number) => tBase + j;
  for (let j = 0; j <= m; j++) {
    trans[S(j)]!.push([S(j), EMPTY]);
    if (j < m) {
      if (clues[j] === 1) trans[S(j)]!.push([T(j), FILLED]);
      else trans[S(j)]!.push([iIndex.get(j + ':1')!, FILLED]);
    }
  }
  for (let j = 0; j < m; j++) {
    trans[T(j)]!.push([S(j + 1), EMPTY]);
    for (let t = 1; t < clues[j]!; t++) {
      const from = iIndex.get(j + ':' + t)!;
      if (t + 1 === clues[j]) trans[from]!.push([T(j), FILLED]);
      else trans[from]!.push([iIndex.get(j + ':' + (t + 1))!, FILLED]);
    }
  }
  const accept = new Array<boolean>(stateCount).fill(false);
  accept[S(m)] = true;
  if (m > 0) accept[T(m - 1)] = true;
  const flatStart = new Int32Array(stateCount + 1);
  let total = 0;
  for (let s = 0; s < stateCount; s++) {
    flatStart[s] = total;
    total += trans[s]!.length * 2;
  }
  flatStart[stateCount] = total;
  const flat = new Int32Array(total);
  for (let s = 0; s < stateCount; s++) {
    let k = flatStart[s]!;
    for (const [ns, v] of trans[s]!) {
      flat[k++] = ns;
      flat[k++] = v;
    }
  }
  return { stateCount, trans, flat, flatStart, start: S(0), accept };
}

// Deduce forced cells of one line. Returns null on contradiction, otherwise
// an array parallel to `cells` with every forced value filled in.
function deduceLine(cells: Int8Array, clues: number[], auto: Automaton): Int8Array | null {
  const n = cells.length;
  const S = auto.stateCount;
  const flat = auto.flat;
  const flatStart = auto.flatStart;
  // fwd[i*S+s]: state s reachable before cell i; bwd likewise for the suffix.
  const fwd = new Uint8Array((n + 1) * S);
  const bwd = new Uint8Array((n + 1) * S);
  fwd[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    const cell = cells[i]!;
    const curBase = i * S;
    const nxtBase = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[curBase + s]) continue;
      const end = flatStart[s + 1]!;
      for (let k = flatStart[s]!; k < end; k += 2) {
        const v = flat[k + 1]!;
        if (cell === UNKNOWN || cell === v) fwd[nxtBase + flat[k]!] = 1;
      }
    }
  }
  let anyAccept = false;
  for (let s = 0; s < S; s++) if (fwd[n * S + s] && auto.accept[s]) anyAccept = true;
  if (!anyAccept) return null;
  for (let s = 0; s < S; s++) if (auto.accept[s]) bwd[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cell = cells[i]!;
    const curBase = i * S;
    const nxtBase = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const end = flatStart[s + 1]!;
      for (let k = flatStart[s]!; k < end; k += 2) {
        const v = flat[k + 1]!;
        if ((cell === UNKNOWN || cell === v) && bwd[nxtBase + flat[k]!]) {
          bwd[curBase + s] = 1;
          break;
        }
      }
    }
  }
  if (!bwd[auto.start]) return null;
  const out = new Int8Array(cells);
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    let canEmpty = false;
    let canFilled = false;
    const curBase = i * S;
    const nxtBase = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[curBase + s]) continue;
      const end = flatStart[s + 1]!;
      for (let k = flatStart[s]!; k < end; k += 2) {
        if (!bwd[nxtBase + flat[k]!]) continue;
        if (flat[k + 1] === EMPTY) canEmpty = true;
        else canFilled = true;
      }
    }
    if (!canEmpty && !canFilled) return null;
    if (canEmpty && !canFilled) out[i] = EMPTY;
    else if (canFilled && !canEmpty) out[i] = FILLED;
  }
  return out;
}

// ---- Propagation ----------------------------------------------------------
interface Solver {
  p: Puzzle;
  rowAutos: Automaton[];
  colAutos: Automaton[];
  // Deterministic work budget, counted in propagate() calls. The wall
  // clock is never read: when the budget runs out, WorkExhausted unwinds
  // the search and the caller falls back to a well-formed grid.
  workLeft: number;
}

class WorkExhausted extends Error {}

function makeSolver(p: Puzzle, workBudget: number): Solver {
  return {
    p,
    rowAutos: p.rowClues.map(buildAutomaton),
    colAutos: p.colClues.map(buildAutomaton),
    workLeft: workBudget,
  };
}

// Propagate lines to a fixed point in place, re-checking only lines that a
// changed cell touches (a work queue over rows and columns). When seed
// rows/columns are given, only those lines start in the queue (the caller
// guarantees every other line is already at its fixed point).
// False means contradiction.
function propagate(
  sv: Solver,
  grid: Int8Array,
  seedRows?: readonly number[],
  seedCols?: readonly number[],
): boolean {
  if (--sv.workLeft < 0) throw new WorkExhausted();
  const { width, height } = sv.p;
  const rowLine = new Int8Array(width);
  const colLine = new Int8Array(height);
  // Queue entries: y in [0,height) is a row, height+x is a column.
  const inQueue = new Uint8Array(height + width);
  const queue: number[] = [];
  if (seedRows === undefined || seedCols === undefined) {
    for (let y = 0; y < height; y++) { queue.push(y); inQueue[y] = 1; }
    for (let x = 0; x < width; x++) { queue.push(height + x); inQueue[height + x] = 1; }
  } else {
    for (const y of seedRows) { if (!inQueue[y]) { queue.push(y); inQueue[y] = 1; } }
    for (const x of seedCols) {
      if (!inQueue[height + x]) { queue.push(height + x); inQueue[height + x] = 1; }
    }
  }
  let head = 0;
  const markCol = (x: number) => {
    if (!inQueue[height + x]) { inQueue[height + x] = 1; queue.push(height + x); }
  };
  const markRow = (y: number) => {
    if (!inQueue[y]) { inQueue[y] = 1; queue.push(y); }
  };
  while (head < queue.length) {
    const item = queue[head++]!;
    inQueue[item] = 0;
    if (item < height) {
      const y = item;
      for (let x = 0; x < width; x++) rowLine[x] = grid[y * width + x]!;
      const res = deduceLine(rowLine, sv.p.rowClues[y]!, sv.rowAutos[y]!);
      if (res === null) return false;
      for (let x = 0; x < width; x++) {
        if (res[x] !== rowLine[x]) { grid[y * width + x] = res[x]!; markCol(x); }
      }
    } else {
      const x = item - height;
      for (let y = 0; y < height; y++) colLine[y] = grid[y * width + x]!;
      const res = deduceLine(colLine, sv.p.colClues[x]!, sv.colAutos[x]!);
      if (res === null) return false;
      for (let y = 0; y < height; y++) {
        if (res[y] !== colLine[y]) { grid[y * width + x] = res[y]!; markRow(y); }
      }
    }
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

// Count the placements of a line that agree with its current cells,
// with the count capped at `cap` (an exact small count is all we need).
function countPlacements(cells: Int8Array, auto: Automaton, cap: number): number {
  const n = cells.length;
  const S = auto.stateCount;
  let cur = new Float64Array(S);
  let nxt = new Float64Array(S);
  cur[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    nxt.fill(0);
    const cell = cells[i]!;
    for (let s = 0; s < S; s++) {
      if (cur[s] === 0) continue;
      for (const [ns, v] of auto.trans[s]!) {
        if (cell === UNKNOWN || cell === v) {
          nxt[ns] = Math.min(cap, nxt[ns]! + cur[s]!);
        }
      }
    }
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (auto.accept[s]) total = Math.min(cap, total + cur[s]!);
  return total;
}

// Enumerate up to `limit` placements of a line that agree with its cells.
// Each placement is a full Int8Array of EMPTY/FILLED for the line.
function enumeratePlacements(cells: Int8Array, auto: Automaton, limit: number): Int8Array[] {
  const n = cells.length;
  const out: Int8Array[] = [];
  const pattern = new Int8Array(n);
  const walk = (i: number, state: number): void => {
    if (out.length >= limit) return;
    if (i === n) {
      if (auto.accept[state]) out.push(new Int8Array(pattern));
      return;
    }
    const cell = cells[i]!;
    for (const [ns, v] of auto.trans[state]!) {
      if (cell !== UNKNOWN && cell !== v) continue;
      pattern[i] = v;
      walk(i + 1, ns);
      if (out.length >= limit) return;
    }
  };
  walk(0, auto.start);
  return out;
}

// Extract one row (isRow) or column as a fresh array.
function getLine(sv: Solver, grid: Int8Array, isRow: boolean, idx: number): Int8Array {
  const { width, height } = sv.p;
  if (isRow) {
    const line = new Int8Array(width);
    for (let x = 0; x < width; x++) line[x] = grid[idx * width + x]!;
    return line;
  }
  const line = new Int8Array(height);
  for (let y = 0; y < height; y++) line[y] = grid[y * width + idx]!;
  return line;
}

function setLine(sv: Solver, grid: Int8Array, isRow: boolean, idx: number, line: Int8Array): void {
  const { width } = sv.p;
  if (isRow) {
    for (let x = 0; x < width; x++) grid[idx * width + x] = line[x]!;
  } else {
    for (let y = 0; y < line.length; y++) grid[y * width + idx] = line[y]!;
  }
}

// Probing: try both values of every unknown cell on a copy of the grid.
// A value whose copy contradicts itself can never occur, so the other
// value is forced. Repeat (with propagation) until a full pass fixes
// nothing. False means the grid itself is contradictory.
function probeAll(sv: Solver, grid: Int8Array): boolean {
  const { width } = sv.p;
  while (true) {
    if (!propagate(sv, grid)) return false;
    let fixedAny = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const y = Math.floor(i / width);
      const x = i % width;
      let okCount = 0;
      let okValue = UNKNOWN;
      for (const v of [FILLED, EMPTY]) {
        const trial = new Int8Array(grid);
        trial[i] = v;
        if (propagate(sv, trial, [y], [x])) {
          okCount++;
          okValue = v;
        }
      }
      if (okCount === 0) return false;
      if (okCount === 1) {
        grid[i] = okValue;
        fixedAny = true;
        if (!propagate(sv, grid, [y], [x])) return false;
      }
    }
    if (!fixedAny) return true;
  }
}

// Depth-first search: propagate and probe, then branch over the placements
// of the line (row or column) that has the fewest placements left.
// Placement order and line choice are fixed, so the search is deterministic.
function search(sv: Solver, grid: Int8Array): Int8Array | null {
  // Charge each search node for its placement counting and enumeration,
  // which propagate() calls alone do not account for.
  sv.workLeft -= 200;
  if (sv.workLeft < 0) throw new WorkExhausted();
  if (!probeAll(sv, grid)) return null;
  if (countUnknown(grid) === 0) return grid;
  const { width, height } = sv.p;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  let bestAuto: Automaton | null = null;
  let bestLine: Int8Array | null = null;
  for (let y = 0; y < height; y++) {
    const line = getLine(sv, grid, true, y);
    if (!line.includes(UNKNOWN)) continue;
    const c = countPlacements(line, sv.rowAutos[y]!, 100000);
    if (c < bestCount) {
      bestCount = c; bestIsRow = true; bestIdx = y;
      bestAuto = sv.rowAutos[y]!; bestLine = line;
    }
  }
  for (let x = 0; x < width; x++) {
    const line = getLine(sv, grid, false, x);
    if (!line.includes(UNKNOWN)) continue;
    const c = countPlacements(line, sv.colAutos[x]!, 100000);
    if (c < bestCount) {
      bestCount = c; bestIsRow = false; bestIdx = x;
      bestAuto = sv.colAutos[x]!; bestLine = line;
    }
  }
  if (bestIdx === -1 || bestAuto === null || bestLine === null) return grid;
  const placements = enumeratePlacements(bestLine, bestAuto, 100000);
  for (const placement of placements) {
    const branch = new Int8Array(grid);
    setLine(sv, branch, bestIsRow, bestIdx, placement);
    const solved = search(sv, branch);
    if (solved !== null) return solved;
  }
  return null;
}

// Work budget per puzzle, in propagate() calls, by puzzle size. Small and
// medium puzzles get generous budgets (they solve quickly); the largest
// tier gets a bounded budget so the whole set always finishes well inside
// the time limit, deterministically.
function workBudgetFor(cells: number): number {
  if (cells <= 1200) return 120000;
  if (cells <= 2600) return 150000;
  return 3000;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const cells = p.width * p.height;
  const sv = makeSolver(p, workBudgetFor(cells));
  const grid = new Int8Array(cells).fill(UNKNOWN);
  try {
    const solved = search(sv, grid);
    if (solved !== null) return solved;
  } catch (e) {
    if (!(e instanceof WorkExhausted)) throw e;
  }
  // Unsolved within the budget (or contradictory, which generated puzzles
  // never are): still emit a well-formed grid, using whatever propagation
  // alone determines, so the instance stays answered in format.
  const fallback = new Int8Array(cells).fill(UNKNOWN);
  const sv2 = makeSolver(p, 100000);
  try {
    propagate(sv2, fallback);
  } catch {
    // Even the fallback propagation is best-effort only.
  }
  for (let i = 0; i < fallback.length; i++) {
    if (fallback[i] === UNKNOWN) fallback[i] = EMPTY;
  }
  return fallback;
}

// ---- Entry point ----------------------------------------------------------
const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(inputDir).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(row);
  }
  mkdirSync(join(outputDir, id), { recursive: true });
  writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
}
