// Nonogram solver for make.fun nonogram-solver-01.
//
// Approach: a placement-graph line engine computes, for every line,
// the total weight of placements consistent with per-cell black/white
// weights (supports). On top of it:
//   1. support propagation to a fixpoint,
//   2. damped belief propagation (BP) over the supports, giving a
//      per-cell P(black) belief,
//   3. staged belief-guided DFS with growing BP sweep counts and
//      node caps, plus a greedy decimation stage that commits
//      confident cells to break up flat belief regions.
// All budgets are deterministic work units (line-engine calls),
// never wall-clock time, so two runs produce byte-identical output.
// Every puzzle always gets a full board written: unsolved puzzles
// fall back to the root-propagated board with belief signs filled in.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from "node:fs";
import { join } from "node:path";

// ---------------------------------------------------------- line engine
// Placement-graph line automaton. States are (blockIndex, pos):
// blocks[0..bi-1] are placed and the next undecided cell is pos.
// Edges: white step (bi,pos)->(bi,pos+1); run placement
// (bi,pos)->(bi+1,pos+len+1) covering [pos,pos+len) black and pos+len
// white as separator (a final run may end exactly at L).
// Forward/backward path weights over this DAG give per-cell black and
// white supports for arbitrary per-cell weights wB/wW.
// Returns false on contradiction (total path weight 0).
function lineSupports(
  L: number,
  blocks: number[],
  wB: Float64Array,
  wW: Float64Array,
  supB: Float64Array,
  supW: Float64Array,
): boolean {
  const K = blocks.length;
  const W = L + 2;
  const nNodes = (K + 1) * W;
  const F = new Float64Array(nNodes);
  const B = new Float64Array(nNodes);
  // Prefix products of wB for O(1) run weights; zeros counted
  // separately (a plain prefix product breaks once a zero appears).
  const pre = new Float64Array(L + 1);
  const preZ = new Int32Array(L + 1);
  pre[0] = 1;
  for (let i = 0; i < L; i++) {
    pre[i + 1] = pre[i] * (wB[i] === 0 ? 1 : wB[i]);
    preZ[i + 1] = preZ[i] + (wB[i] === 0 ? 1 : 0);
  }
  const runWeight = (s: number, len: number): number => {
    if (preZ[s + len] - preZ[s] > 0) return 0;
    return pre[s + len] / pre[s];
  };
  const id = (bi: number, pos: number) => bi * W + pos;
  // Forward: pos ascending, bi ascending is a valid topological
  // order because every edge increases pos.
  F[id(0, 0)] = 1;
  for (let pos = 0; pos <= L; pos++) {
    for (let bi = 0; bi <= K; bi++) {
      const f = F[id(bi, pos)];
      if (f === 0) continue;
      if (pos < L) {
        if (wW[pos] > 0) F[id(bi, pos + 1)] += f * wW[pos];
        if (bi < K) {
          const len = blocks[bi];
          const end = pos + len;
          if (end <= L) {
            const rw = runWeight(pos, len);
            if (rw > 0) {
              if (end === L) F[id(bi + 1, L)] += f * rw;
              else if (wW[end] > 0) F[id(bi + 1, end + 1)] += f * rw * wW[end];
            }
          }
        }
      }
    }
  }
  const total = F[id(K, L)];
  if (total === 0) return false;
  // Backward.
  B[id(K, L)] = 1;
  for (let pos = L; pos >= 0; pos--) {
    for (let bi = K; bi >= 0; bi--) {
      if (bi === K && pos === L) continue;
      let v = 0;
      if (pos < L) {
        if (wW[pos] > 0) v += wW[pos] * B[id(bi, pos + 1)];
        if (bi < K) {
          const len = blocks[bi];
          const end = pos + len;
          if (end <= L) {
            const rw = runWeight(pos, len);
            if (rw > 0) {
              if (end === L) v += rw * B[id(bi + 1, L)];
              else if (wW[end] > 0) v += rw * wW[end] * B[id(bi + 1, end + 1)];
            }
          }
        }
      }
      B[id(bi, pos)] = v;
    }
  }
  // Supports per cell.
  supB.fill(0);
  supW.fill(0);
  for (let pos = 0; pos < L; pos++) {
    for (let bi = 0; bi <= K; bi++) {
      const f = F[id(bi, pos)];
      if (f === 0) continue;
      if (wW[pos] > 0) {
        const b = B[id(bi, pos + 1)];
        if (b > 0) supW[pos] += f * wW[pos] * b;
      }
      if (bi < K) {
        const len = blocks[bi];
        const end = pos + len;
        if (end > L) continue;
        const rw = runWeight(pos, len);
        if (rw === 0) continue;
        if (end === L) {
          const b = B[id(bi + 1, L)];
          if (b === 0) continue;
          const wgt = f * rw * b;
          for (let c = pos; c < end; c++) supB[c] += wgt;
        } else if (wW[end] > 0) {
          const b = B[id(bi + 1, end + 1)];
          if (b === 0) continue;
          const wgt = f * rw * wW[end] * b;
          for (let c = pos; c < end; c++) supB[c] += wgt;
          supW[end] += wgt;
        }
      }
    }
  }
  return true;
}

// ------------------------------------------------------------- solver
const UNKNOWN = 0, BLACK = 1, WHITE = -1;

let WORK = 0; // global deterministic work meter (line-engine calls)

class Board {
  w: number; h: number; cells: Int8Array;
  rowClues: number[][]; colClues: number[][];
  constructor(w: number, h: number, rowClues: number[][], colClues: number[][]) {
    this.w = w; this.h = h; this.cells = new Int8Array(w * h);
    this.rowClues = rowClues; this.colClues = colClues;
  }
}

function parsePuzzle(text: string): Board {
  const lines = text.trim().split("\n");
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let y = 0; y < h; y++) {
    const s = lines[1 + y].trim();
    rowClues.push(s === "0" ? [] : s.split(/\s+/).map(Number));
  }
  for (let x = 0; x < w; x++) {
    const s = lines[1 + h + x].trim();
    colClues.push(s === "0" ? [] : s.split(/\s+/).map(Number));
  }
  return new Board(w, h, rowClues, colClues);
}

// Support propagation to fixpoint. Returns 0 ok, 1 contradiction.
function propagate(board: Board, seedRows: number[] | null, seedCols: number[] | null): number {
  const { w, h, cells } = board;
  const maxL = Math.max(w, h);
  const wB = new Float64Array(maxL), wW = new Float64Array(maxL);
  const supB = new Float64Array(maxL), supW = new Float64Array(maxL);
  const queueR: number[] = seedRows ? [...seedRows] : [...Array(h).keys()];
  const queueC: number[] = seedCols ? [...seedCols] : [...Array(w).keys()];
  const inQR = new Uint8Array(h), inQC = new Uint8Array(w);
  for (const r of queueR) inQR[r] = 1;
  for (const c of queueC) inQC[c] = 1;
  let changed = true;
  let rounds = 0;
  while (changed) {
    changed = false;
    if (++rounds > 100000) return 1;
    while (queueR.length > 0) {
      const r = queueR.pop() as number; inQR[r] = 0;
      for (let c = 0; c < w; c++) {
        const v = cells[r * w + c];
        wB[c] = v === WHITE ? 0 : 1;
        wW[c] = v === BLACK ? 0 : 1;
      }
      WORK++;
      if (!lineSupports(w, board.rowClues[r], wB, wW, supB, supW)) return 1;
      for (let c = 0; c < w; c++) {
        const i = r * w + c;
        if (cells[i] !== UNKNOWN) continue;
        if (supB[c] === 0 && supW[c] > 0) {
          cells[i] = WHITE; changed = true;
          if (!inQC[c]) { inQC[c] = 1; queueC.push(c); }
        } else if (supW[c] === 0 && supB[c] > 0) {
          cells[i] = BLACK; changed = true;
          if (!inQC[c]) { inQC[c] = 1; queueC.push(c); }
        }
      }
    }
    while (queueC.length > 0) {
      const c = queueC.pop() as number; inQC[c] = 0;
      for (let r = 0; r < h; r++) {
        const v = cells[r * w + c];
        wB[r] = v === WHITE ? 0 : 1;
        wW[r] = v === BLACK ? 0 : 1;
      }
      WORK++;
      if (!lineSupports(h, board.colClues[c], wB, wW, supB, supW)) return 1;
      for (let r = 0; r < h; r++) {
        const i = r * w + c;
        if (cells[i] !== UNKNOWN) continue;
        if (supB[r] === 0 && supW[r] > 0) {
          cells[i] = WHITE; changed = true;
          if (!inQR[r]) { inQR[r] = 1; queueR.push(r); }
        } else if (supW[r] === 0 && supB[r] > 0) {
          cells[i] = BLACK; changed = true;
          if (!inQR[r]) { inQR[r] = 1; queueR.push(r); }
        }
      }
    }
  }
  return 0;
}

function countUnknown(board: Board): number {
  let n = 0;
  for (let i = 0; i < board.cells.length; i++) if (board.cells[i] === UNKNOWN) n++;
  return n;
}

function clueEq(line: ArrayLike<number>, blocks: number[]): boolean {
  const got: number[] = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === BLACK) run++;
    else if (run > 0) { got.push(run); run = 0; }
  }
  if (run > 0) got.push(run);
  return got.length === blocks.length && got.every((v, i) => v === blocks[i]);
}

function solvedOk(board: Board): boolean {
  if (countUnknown(board) > 0) return false;
  for (let r = 0; r < board.h; r++) {
    const line = board.cells.slice(r * board.w, (r + 1) * board.w);
    if (!clueEq(line, board.rowClues[r])) return false;
  }
  for (let c = 0; c < board.w; c++) {
    const line = new Int8Array(board.h);
    for (let r = 0; r < board.h; r++) line[r] = board.cells[r * board.w + c];
    if (!clueEq(line, board.colClues[c])) return false;
  }
  return true;
}

// Damped belief propagation over line supports.
function bp(board: Board, sweeps: number): Float64Array {
  const { w, h, cells } = board;
  const mR = new Float64Array(w * h).fill(0.5);
  const mC = new Float64Array(w * h).fill(0.5);
  const maxL = Math.max(w, h);
  const wB = new Float64Array(maxL), wW = new Float64Array(maxL);
  const supB = new Float64Array(maxL), supW = new Float64Array(maxL);
  const CLAMP = 0.001, DAMP = 0.5;
  for (let sw = 0; sw < sweeps; sw++) {
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const i = r * w + c;
        if (cells[i] === BLACK) { wB[c] = 1; wW[c] = 0; }
        else if (cells[i] === WHITE) { wB[c] = 0; wW[c] = 1; }
        else { wB[c] = mC[i]; wW[c] = 1 - mC[i]; }
      }
      WORK++;
      if (!lineSupports(w, board.rowClues[r], wB, wW, supB, supW)) continue;
      for (let c = 0; c < w; c++) {
        const i = r * w + c;
        if (cells[i] !== UNKNOWN) continue;
        const outB = supB[c] / Math.max(mC[i], 1e-12);
        const outW = supW[c] / Math.max(1 - mC[i], 1e-12);
        if (outB === 0 && outW === 0) continue;
        let p = outB / (outB + outW);
        if (!Number.isFinite(p)) continue;
        p = Math.min(1 - CLAMP, Math.max(CLAMP, p));
        mR[i] = (1 - DAMP) * mR[i] + DAMP * p;
      }
    }
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) {
        const i = r * w + c;
        if (cells[i] === BLACK) { wB[r] = 1; wW[r] = 0; }
        else if (cells[i] === WHITE) { wB[r] = 0; wW[r] = 1; }
        else { wB[r] = mR[i]; wW[r] = 1 - mR[i]; }
      }
      WORK++;
      if (!lineSupports(h, board.colClues[c], wB, wW, supB, supW)) continue;
      for (let r = 0; r < h; r++) {
        const i = r * w + c;
        if (cells[i] !== UNKNOWN) continue;
        const outB = supB[r] / Math.max(mR[i], 1e-12);
        const outW = supW[r] / Math.max(1 - mR[i], 1e-12);
        if (outB === 0 && outW === 0) continue;
        let p = outB / (outB + outW);
        if (!Number.isFinite(p)) continue;
        p = Math.min(1 - CLAMP, Math.max(CLAMP, p));
        mC[i] = (1 - DAMP) * mC[i] + DAMP * p;
      }
    }
  }
  const belief = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const a = mR[i], b = mC[i];
    belief[i] = (a * b) / (a * b + (1 - a) * (1 - b));
  }
  return belief;
}

// Belief-guided bounded DFS; also stops at the work cap.
function dfs(board: Board, beliefs: Float64Array, nodeCap: number, workCap: number): number {
  let nodes = 0;
  let budgetOut = false;
  const rec = (): boolean => {
    let idx = -1, best = -1;
    for (let i = 0; i < board.cells.length; i++) {
      if (board.cells[i] !== UNKNOWN) continue;
      const c = Math.abs(beliefs[i] - 0.5);
      if (c > best) { best = c; idx = i; }
    }
    if (idx < 0) return true;
    if (nodes >= nodeCap || WORK >= workCap) { budgetOut = true; return false; }
    nodes++;
    const pref = beliefs[idx] > 0.5 ? BLACK : WHITE;
    const r = Math.floor(idx / board.w), c = idx % board.w;
    for (const val of [pref, -pref]) {
      const snap = board.cells.slice();
      board.cells[idx] = val;
      const pr = propagate(board, [r], [c]);
      if (pr === 0 && rec()) return true;
      board.cells.set(snap);
      if (budgetOut) return false;
    }
    return false;
  };
  const ok = rec();
  return ok ? 0 : budgetOut ? 2 : 1;
}

// Greedy decimation: commit unknown cells in belief-confidence
// order, propagating after each commit. A contradiction flips the
// cell (the belief was wrong, which is itself information); a
// contradiction on the flipped value too aborts the decimation and
// the caller rolls back.
function decimate(board: Board, beliefs: Float64Array, floor: number, workCap: number): number {
  const order: number[] = [];
  for (let i = 0; i < board.cells.length; i++) {
    if (board.cells[i] === UNKNOWN && Math.abs(beliefs[i] - 0.5) >= floor) order.push(i);
  }
  order.sort((a, b) => Math.abs(beliefs[b] - 0.5) - Math.abs(beliefs[a] - 0.5));
  for (const idx of order) {
    if (WORK >= workCap) return 2;
    if (board.cells[idx] !== UNKNOWN) continue;
    const pref = beliefs[idx] > 0.5 ? BLACK : WHITE;
    const r = Math.floor(idx / board.w), c = idx % board.w;
    let done = false;
    for (const val of [pref, -pref]) {
      const snap = board.cells.slice();
      board.cells[idx] = val;
      const pr = propagate(board, [r], [c]);
      if (pr === 0) { done = true; break; }
      board.cells.set(snap);
    }
    if (!done) return 1;
  }
  return 0;
}

// Solve one puzzle within the work budget ending at workCap.
// Returns true when a verified solution is on the board; otherwise
// the board holds root propagation plus a belief-filled completion.
function solveOne(board: Board, workCap: number): boolean {
  if (propagate(board, null, null) !== 0) return false;
  if (solvedOk(board)) return true;
  const rootSnap = board.cells.slice();
  let lastBeliefs: Float64Array | null = null;
  const stages: [number, number][] = [[10, 400], [20, 1600], [40, 6400], [80, 25600]];
  for (const [sweeps, cap] of stages) {
    if (WORK >= workCap) break;
    const beliefs = bp(board, sweeps);
    lastBeliefs = beliefs;
    const snap = board.cells.slice();
    dfs(board, beliefs, cap, workCap);
    if (solvedOk(board)) return true;
    board.cells.set(snap);
    if (sweeps === 40 && WORK < workCap) {
      const beliefs2 = bp(board, 40);
      lastBeliefs = beliefs2;
      const snap2 = board.cells.slice();
      if (decimate(board, beliefs2, 0.2, workCap) === 0) {
        if (solvedOk(board)) return true;
        const beliefs3 = bp(board, 20);
        lastBeliefs = beliefs3;
        dfs(board, beliefs3, 25600, workCap);
        if (solvedOk(board)) return true;
      }
      board.cells.set(snap2);
    }
  }
  board.cells.set(rootSnap);
  if (lastBeliefs) {
    for (let i = 0; i < board.cells.length; i++) {
      if (board.cells[i] === UNKNOWN) board.cells[i] = lastBeliefs[i] > 0.5 ? BLACK : WHITE;
    }
  } else {
    for (let i = 0; i < board.cells.length; i++) {
      if (board.cells[i] === UNKNOWN) board.cells[i] = WHITE;
    }
  }
  return false;
}

// ------------------------------------------------------------ driver
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const TOTAL_WORK = 500000;
const ids = readdirSync(INPUT_DIR).sort();
const jobs = ids.map((id) => ({ id, board: parsePuzzle(readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8")) }));
jobs.sort((a, b) => a.board.w * a.board.h - b.board.w * b.board.h || (a.id < b.id ? -1 : 1));
for (let k = 0; k < jobs.length; k++) {
  const { id, board } = jobs[k];
  const left = jobs.length - k;
  const grant = Math.min(WORK + 200000, WORK + Math.max(30000, Math.floor((TOTAL_WORK - WORK) / left)));
  solveOne(board, Math.min(grant, TOTAL_WORK));
  const rows: string[] = [];
  for (let r = 0; r < board.h; r++) {
    let s = "";
    for (let c = 0; c < board.w; c++) s += board.cells[r * board.w + c] === BLACK ? "#" : ".";
    rows.push(s);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, "solution.txt"), rows.join("\n") + "\n");
}
