// nonogram-solver-01 — plan B6 implementation.
// Single-pool budgeted solver: propagation (automaton DP) + probing +
// bounded search, all charged against one work pool per puzzle so the
// total work is strictly bounded by constants (no wall-clock reads).
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from "node:fs";
import { join } from "node:path";

// ---------------------------------------------------------------- config
// Band by max dimension: 0 small (<=25), 1 small-mid (<=30), 2 mid (<=50),
// 3 large (>50). Constants are the plan B6 section 2.2 initial values.
interface BandCfg {
  cProp: number; xCount: number; pProbe: number;
  nodes: number; eNode: number; xNode: number; tProbe: number;
  reserve: number;
}
const BANDS: BandCfg[] = [
  { cProp: 5500000,  xCount: 20000,  pProbe: 6000000,  nodes: 20, eNode: 1000000, xNode: 20000,  tProbe: 60,  reserve: 21625 },
  { cProp: 7000000,  xCount: 40000,  pProbe: 10000000, nodes: 20, eNode: 2000000, xNode: 40000,  tProbe: 80,  reserve: 30700 },
  { cProp: 50000000, xCount: 1000000, pProbe: 160000000, nodes: 10, eNode: 4000000, xNode: 100000, tProbe: 240, reserve: 83500 },
  { cProp: 29000000, xCount: 200000, pProbe: 48000000, nodes: 0, eNode: 8000000, xNode: 150000, tProbe: 16,  reserve: 162700 },
];
// Note (E4 measurement): band-3 search was tried at nodes=10 and
// reverted. One large puzzle burned ~14s in search for zero cells
// fixed (root block branch: 38 cells; first child ate the whole slice;
// ~62ms/node from the per-node full-line scan). With 4 large puzzles
// per set that alone breaks the 60s set budget, so band 3 stays
// search-off in E4; the large band needs a different approach (E5).
// Search behaviour knobs (adjusted by the tuning experiments, section 6.1).
const E_EVAL = 1000000;      // per-side candidate evaluation cap
const SAFETY_NET = false;    // true -> nodes forced to 0 (safety-net config)
const PROBE_FIRST_LARGER = true; // trial order: side fixing more cells first
const BLOCK_BRANCH = true;   // E4/E5: branch on a block's start position; E5 repeats it at deeper fixpoints with per-child slice shares
const BLOCK_MAX_DEPTH = 0;  // E5: deepest node that may open a block branch
const PROBE_COMMON = true;   // E6: adopt cells both probe assumptions agree on
// Per-child slice splitting per branch kind (E5 experiment knobs; the
// E5 combined run scored 50, so the kinds are being separated to find
// which split helps and which hurts).
const SPLIT_BLOCK = true;
const SPLIT_LINE = false;
const SPLIT_CELL = false;

function bandOf(w: number, h: number): number {
  const m = Math.max(w, h);
  if (m <= 25) return 0;
  if (m <= 30) return 1;
  if (m <= 50) return 2;
  return 3;
}
function cTrialOf(cfg: BandCfg): number {
  return Math.min(4000000, Math.floor(cfg.cProp / 7));
}

// ---------------------------------------------------------------- meter
// One pool per puzzle. Mechanisms draw through sub-cap contexts; the
// reserve is untouchable by mechanisms (verification + output only).
// Writes pre-charge 9 units (write 3 + trail record 3 + rollback 3);
// rollback consumes only the pre-paid escrow, never the pool again.
class Meter {
  pool: number;
  escrow: number;
  constructor(total: number) { this.pool = total; this.escrow = 0; }
}
class Ctx {
  meter: Meter; cap: number; reserve: number;
  constructor(meter: Meter, cap: number, reserve: number) {
    this.meter = meter; this.cap = cap; this.reserve = reserve;
  }
  // Charge n units; returns false (charging nothing) if it does not fit.
  charge(n: number): boolean {
    if (n > this.cap) return false;
    if (n > this.meter.pool - this.reserve) return false;
    this.cap -= n; this.meter.pool -= n; return true;
  }
  // Charge one cell write (9 units incl. rollback escrow).
  chargeWrite(): boolean {
    if (!this.charge(9)) return false;
    this.meter.escrow += 3; return true;
  }
}

// ---------------------------------------------------------------- board
const UNKNOWN = 0, BLACK = 1, WHITE = -1;
class Board {
  w: number; h: number; cells: Int8Array;
  rowClues: number[][]; colClues: number[][];
  trail: number[] = [];           // cell indices in write order
  atFixpoint = false;             // fixpoint flag (plan 4.1)
  constructor(w: number, h: number, rowClues: number[][], colClues: number[][]) {
    this.w = w; this.h = h;
    this.cells = new Int8Array(w * h);
    this.rowClues = rowClues; this.colClues = colClues;
  }
  // Write a cell (already charged by caller). Records the trail entry.
  write(idx: number, val: number): void {
    this.cells[idx] = val;
    this.trail.push(idx);
  }
  checkpoint(): number { return this.trail.length; }
  // Roll back to a checkpoint; rollback cost was pre-paid at write time.
  rollback(cp: number, meter: Meter): void {
    while (this.trail.length > cp) {
      const idx = this.trail.pop() as number;
      this.cells[idx] = UNKNOWN;
      meter.escrow -= 3;
    }
  }
}

// ------------------------------------------------------- line automaton
// For one line, given its current cell states and clue blocks, compute
// for every cell whether BLACK / WHITE is still possible, or report a
// contradiction. Automaton DP over (block index, run length) states.
// State id: bi * (L + 1) + run, run = 0 means "in a gap before block bi",
// run > 0 means "inside block bi with run consecutive blacks so far".
// Returns 0 = ok, 1 = contradiction, 2 = cap reached (partial result).
// On ok, fills canB / canW (Uint8Array of line length).
function solveLine(
  line: Int8Array, blocks: number[], ctx: Ctx,
  canB: Uint8Array, canW: Uint8Array,
  // Optional start constraint: block `con.block` of this line must start
  // exactly at position `con.start`. Writing the block's cells alone
  // cannot pin which block a run belongs to, so the DP itself enforces
  // the start (E4 block branching).
  con: { block: number; start: number } | null = null,
): number {
  const L = line.length;
  const K = blocks.length;
  const stride = L + 1;
  // Constraint in plain numbers so the inner loops stay branch-cheap:
  // cBlock < 0 means "no constraint".
  const cBlock = con === null ? -1 : con.block;
  const cStart = con === null ? -1 : con.start;
  const nStates = (K + 1) * stride;
  const fwd = new Uint8Array((L + 1) * nStates);
  const bwd = new Uint8Array((L + 1) * nStates);
  fwd[0 * nStates + 0] = 1; // pos 0, state (bi=0, run=0)
  // Forward pass.
  for (let pos = 0; pos < L; pos++) {
    if (!ctx.charge(12 * 4)) return 2;
    const cur = pos * nStates, nxt = (pos + 1) * nStates;
    const cell = line[pos];
    for (let bi = 0; bi <= K; bi++) {
      for (let run = 0; run <= L; run++) {
        if (!fwd[cur + bi * stride + run]) continue;
        // From the gap state of the constrained block, WHITE may only
        // stay before the forced start and BLACK may only start at it.
        const gap = bi === cBlock && run === 0;
        const allowW = !gap || pos < cStart;
        const allowB = !gap || pos === cStart;
        // Place WHITE: allowed if run == 0 (gap) or run completes block bi.
        if (cell !== BLACK && allowW) {
          if (run === 0) {
            fwd[nxt + bi * stride + 0] = 1;
          } else if (bi < K && run === blocks[bi]) {
            fwd[nxt + (bi + 1) * stride + 0] = 1;
          }
        }
        // Place BLACK: starts or continues block bi.
        if (cell !== WHITE && allowB) {
          if (bi < K && run < blocks[bi]) {
            fwd[nxt + bi * stride + run + 1] = 1;
          }
        }
      }
    }
  }
  // Accepting states at pos L: (K, 0) or (K-1, run == blocks[K-1]).
  const endBase = L * nStates;
  let anyAccept = false;
  if (fwd[endBase + K * stride + 0]) anyAccept = true;
  if (K > 0 && fwd[endBase + (K - 1) * stride + blocks[K - 1]]) anyAccept = true;
  if (!anyAccept) return 1;
  bwd[endBase + K * stride + 0] = 1;
  if (K > 0) bwd[endBase + (K - 1) * stride + blocks[K - 1]] = 1;
  // Backward pass.
  for (let pos = L - 1; pos >= 0; pos--) {
    if (!ctx.charge(12 * 4)) return 2;
    const cur = pos * nStates, nxt = (pos + 1) * nStates;
    const cell = line[pos];
    for (let bi = 0; bi <= K; bi++) {
      for (let run = 0; run <= L; run++) {
        let reach = false;
        const gap = bi === cBlock && run === 0;
        const allowW = !gap || pos < cStart;
        const allowB = !gap || pos === cStart;
        if (cell !== BLACK && allowW) {
          if (run === 0 && bwd[nxt + bi * stride + 0]) reach = true;
          if (!reach && bi < K && run === blocks[bi] && bwd[nxt + (bi + 1) * stride + 0]) reach = true;
        }
        if (!reach && cell !== WHITE && allowB) {
          if (bi < K && run < blocks[bi] && bwd[nxt + bi * stride + run + 1]) reach = true;
        }
        if (reach) bwd[cur + bi * stride + run] = 1;
      }
    }
  }
  // Per-cell possibilities: a value is possible if some state at pos can
  // take that transition and the successor state can still reach accept.
  for (let pos = 0; pos < L; pos++) {
    if (!ctx.charge(3 * 4)) return 2;
    const cur = pos * nStates, nxt = (pos + 1) * nStates;
    const cell = line[pos];
    let pb = 0, pw = 0;
    for (let bi = 0; bi <= K && !(pb && pw); bi++) {
      for (let run = 0; run <= L; run++) {
        if (!fwd[cur + bi * stride + run]) continue;
        const gap = bi === cBlock && run === 0;
        const allowW = !gap || pos < cStart;
        const allowB = !gap || pos === cStart;
        if (!pw && cell !== BLACK && allowW) {
          if (run === 0 && bwd[nxt + bi * stride + 0]) pw = 1;
          else if (bi < K && run === blocks[bi] && bwd[nxt + (bi + 1) * stride + 0]) pw = 1;
        }
        if (!pb && cell !== WHITE && allowB) {
          if (bi < K && run < blocks[bi] && bwd[nxt + bi * stride + run + 1]) pb = 1;
        }
        if (pb && pw) break;
      }
    }
    canB[pos] = pb; canW[pos] = pw;
    if (!pb && !pw) return 1;
  }
  return 0;
}

// Count placements of a line consistent with current cells, capped.
// Charged at 8 per DP step through ctx. Returns cap+1 when exceeded,
// or -1 when the ctx runs out (caller treats as "unknown / large").
function countPlacements(line: Int8Array, blocks: number[], ctx: Ctx, cap: number): number {
  const L = line.length;
  const K = blocks.length;
  const stride = L + 1;
  const nStates = (K + 1) * stride;
  let cur = new Float64Array(nStates);
  let nxt = new Float64Array(nStates);
  cur[0] = 1;
  for (let pos = 0; pos < L; pos++) {
    if (!ctx.charge(8 * 4)) return -1;
    nxt.fill(0);
    const cell = line[pos];
    for (let bi = 0; bi <= K; bi++) {
      for (let run = 0; run <= L; run++) {
        const v = cur[bi * stride + run];
        if (v === 0) continue;
        if (cell !== BLACK) {
          if (run === 0) nxt[bi * stride + 0] += v;
          else if (bi < K && run === blocks[bi]) nxt[(bi + 1) * stride + 0] += v;
        }
        if (cell !== WHITE) {
          if (bi < K && run < blocks[bi]) nxt[bi * stride + run + 1] += v;
        }
      }
    }
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  let total = cur[K * stride + 0];
  if (K > 0) total += cur[(K - 1) * stride + blocks[K - 1]];
  return total > cap ? cap + 1 : total;
}

// Enumerate every placement of a line consistent with its current cells.
// Same (block index, run length) automaton as solveLine, walked as a
// depth-first recursion over positions (WHITE branch first, then BLACK).
// Returns null when more than cap placements exist or the ctx runs out
// (charge 12 per recursion step, so the cost stays inside the budget).
// Each placement is a full BLACK/WHITE array for the line.
function enumeratePlacements(line: Int8Array, blocks: number[], ctx: Ctx, cap: number): Int8Array[] | null {
  const L = line.length;
  const K = blocks.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L);
  const walk = (pos: number, bi: number, run: number): boolean => {
    if (!ctx.charge(12)) return false;
    if (pos === L) {
      if ((bi === K && run === 0) || (K > 0 && bi === K - 1 && run === blocks[K - 1])) {
        out.push(Int8Array.from(cur));
        return out.length <= cap;
      }
      return true;
    }
    const cell = line[pos];
    if (cell !== BLACK) {
      if (run === 0) {
        cur[pos] = WHITE;
        if (!walk(pos + 1, bi, 0)) return false;
      } else if (bi < K && run === blocks[bi]) {
        cur[pos] = WHITE;
        if (!walk(pos + 1, bi + 1, 0)) return false;
      }
    }
    if (cell !== WHITE && bi < K && run < blocks[bi]) {
      cur[pos] = BLACK;
      if (!walk(pos + 1, bi, run + 1)) return false;
    }
    return true;
  };
  if (!walk(0, 0, 0)) return null;
  return out;
}

// For one line, list every feasible start position of each block, from
// the same (block index, run length) automaton as solveLine: block b
// can start at p iff state (b, 0) is forward-reachable at p, cell p can
// be black, and state (b, 1) at p+1 can still reach an accepting state.
// Returns null when the ctx runs out (caller skips the line); an empty
// array for a block means that block has no feasible start (the line is
// contradictory). Charged like solveLine, 48 per position per pass.
function blockStarts(line: Int8Array, blocks: number[], ctx: Ctx): number[][] | null {
  const L = line.length;
  const K = blocks.length;
  const stride = L + 1;
  const nStates = (K + 1) * stride;
  const fwd = new Uint8Array((L + 1) * nStates);
  const bwd = new Uint8Array((L + 1) * nStates);
  fwd[0] = 1;
  for (let pos = 0; pos < L; pos++) {
    if (!ctx.charge(12 * 4)) return null;
    const cur = pos * nStates, nxt = (pos + 1) * nStates;
    const cell = line[pos];
    for (let bi = 0; bi <= K; bi++) {
      for (let run = 0; run <= L; run++) {
        if (!fwd[cur + bi * stride + run]) continue;
        if (cell !== BLACK) {
          if (run === 0) fwd[nxt + bi * stride + 0] = 1;
          else if (bi < K && run === blocks[bi]) fwd[nxt + (bi + 1) * stride + 0] = 1;
        }
        if (cell !== WHITE && bi < K && run < blocks[bi]) fwd[nxt + bi * stride + run + 1] = 1;
      }
    }
  }
  const endBase = L * nStates;
  let anyAccept = false;
  if (fwd[endBase + K * stride + 0]) anyAccept = true;
  if (K > 0 && fwd[endBase + (K - 1) * stride + blocks[K - 1]]) anyAccept = true;
  if (!anyAccept) return blocks.map(() => []);
  bwd[endBase + K * stride + 0] = 1;
  if (K > 0) bwd[endBase + (K - 1) * stride + blocks[K - 1]] = 1;
  for (let pos = L - 1; pos >= 0; pos--) {
    if (!ctx.charge(12 * 4)) return null;
    const cur = pos * nStates, nxt = (pos + 1) * nStates;
    const cell = line[pos];
    for (let bi = 0; bi <= K; bi++) {
      for (let run = 0; run <= L; run++) {
        let reach = false;
        if (cell !== BLACK) {
          if (run === 0 && bwd[nxt + bi * stride + 0]) reach = true;
          if (!reach && bi < K && run === blocks[bi] && bwd[nxt + (bi + 1) * stride + 0]) reach = true;
        }
        if (!reach && cell !== WHITE && bi < K && run < blocks[bi] && bwd[nxt + bi * stride + run + 1]) reach = true;
        if (reach) bwd[cur + bi * stride + run] = 1;
      }
    }
  }
  const out: number[][] = [];
  for (let b = 0; b < K; b++) {
    const starts: number[] = [];
    for (let p = 0; p < L; p++) {
      if (line[p] === WHITE) continue;
      if (fwd[p * nStates + b * stride + 0] && bwd[(p + 1) * nStates + b * stride + 1]) starts.push(p);
    }
    out.push(starts);
  }
  return out;
}

// ------------------------------------------------------------ propagation
// Line ids: rows 0..h-1, columns h..h+w-1.
// Returns 0 = fixpoint reached, 1 = contradiction, 2 = cap reached.
function getLine(board: Board, id: number, out: Int8Array): void {
  if (id < board.h) {
    const y = id;
    for (let x = 0; x < board.w; x++) out[x] = board.cells[y * board.w + x];
  } else {
    const x = id - board.h;
    for (let y = 0; y < board.h; y++) out[y] = board.cells[y * board.w + x];
  }
}
function lineClues(board: Board, id: number): number[] {
  return id < board.h ? board.rowClues[id] : board.colClues[id - board.h];
}
function lineLen(board: Board, id: number): number {
  return id < board.h ? board.w : board.h;
}
function cellLineCross(board: Board, idx: number): [number, number] {
  const y = Math.floor(idx / board.w), x = idx % board.w;
  return [y, board.h + x];
}

function propagate(
  board: Board, meter: Meter, ctx: Ctx, seedAll: boolean, seed: number[] | null,
  // Optional start constraint for one line (E4 block branching): the
  // branch line's block `con.block` must start at `con.start`.
  con: { id: number; block: number; start: number } | null = null,
): number {
  const nLines = board.h + board.w;
  const inQueue = new Uint8Array(nLines);
  const queue: number[] = [];
  const push = (id: number) => { if (!inQueue[id]) { inQueue[id] = 1; queue.push(id); } };
  if (seedAll || !board.atFixpoint) {
    for (let i = 0; i < nLines; i++) push(i);
  } else if (seed) {
    for (const id of seed) push(id);
  }
  const maxLen = Math.max(board.w, board.h);
  const lineBuf = new Int8Array(maxLen);
  const canB = new Uint8Array(maxLen), canW = new Uint8Array(maxLen);
  let qi = 0;
  while (qi < queue.length) {
    const id = queue[qi++];
    inQueue[id] = 0;
    const len = lineLen(board, id);
    getLine(board, id, lineBuf);
    const line = lineBuf.subarray(0, len);
    const r = solveLine(line, lineClues(board, id), ctx, canB, canW,
      con !== null && con.id === id ? { block: con.block, start: con.start } : null);
    if (r === 1) return 1;
    if (r === 2) { board.atFixpoint = false; return 2; }
    for (let p = 0; p < len; p++) {
      const idx = id < board.h ? id * board.w + p : p * board.w + (id - board.h);
      if (board.cells[idx] !== UNKNOWN) continue;
      let val = 0;
      if (canB[p] && !canW[p]) val = BLACK;
      else if (canW[p] && !canB[p]) val = WHITE;
      if (val !== 0) {
        if (!ctx.chargeWrite()) { board.atFixpoint = false; return 2; }
        board.write(idx, val);
        const [rLine, cLine] = cellLineCross(board, idx);
        push(rLine); push(cLine);
      }
    }
  }
  board.atFixpoint = true;
  return 0;
}

// Nested budget context: child draws from parent cap as it spends.
class SubCtx extends Ctx {
  parent: Ctx; startCap: number;
  constructor(parent: Ctx, cap: number) {
    super(parent.meter, cap, parent.reserve);
    this.parent = parent; this.startCap = cap;
  }
  settle(): void {
    // Clamp at 0: sibling contexts debit the shared pool directly, so a
    // raw subtraction can overshoot; a negative cap would refuse every
    // later charge and fake a budget-out. The pool stays the hard bound.
    this.parent.cap = Math.max(0, this.parent.cap - (this.startCap - this.cap));
  }
}

// ---------------------------------------------------------------- probing
// Returns 0 = done (fixpoint kept), 1 = contradiction, 2 = budget out.
function probe(board: Board, meter: Meter, cfg: BandCfg): number {
  const probeCtx = new Ctx(meter, cfg.pProbe, cfg.reserve);
  const cTrial = cTrialOf(cfg);
  // E6: snapshots of the two trial boards. A cell fixed to the same
  // value under both assumptions is entailed by the board alone, even
  // when neither assumption contradicts — plain propagation cannot
  // derive it, because it only follows one line at a time.
  const snapB = new Int8Array(board.cells.length);
  const snapW = new Int8Array(board.cells.length);
  for (let round = 0; round < 8; round++) {
    // Extract candidate cells from the lines with fewest placements.
    const extractCtx = new SubCtx(probeCtx, cfg.xCount);
    const counts: { id: number; n: number }[] = [];
    const maxLen = Math.max(board.w, board.h);
    const lineBuf = new Int8Array(maxLen);
    const nLines = board.h + board.w;
    for (let id = 0; id < nLines; id++) {
      const len = lineLen(board, id);
      getLine(board, id, lineBuf);
      const n = countPlacements(lineBuf.subarray(0, len), lineClues(board, id), extractCtx, 1000000);
      if (n > 1) counts.push({ id, n: n < 0 ? 1000001 : n });
    }
    extractCtx.settle();
    // Candidate cells ordered by key = rowPlacements * colPlacements
    // (ascending, tie by cell index) so candidates spread across the grid
    // instead of concentrating on the ~3 fewest-placement lines.
    const countById = new Map<number, number>();
    for (const { id, n } of counts) countById.set(id, n);
    const BIG = 1000001;
    const scored: { idx: number; key: number }[] = [];
    for (let y = 0; y < board.h; y++) {
      for (let x = 0; x < board.w; x++) {
        const idx = y * board.w + x;
        if (board.cells[idx] !== UNKNOWN) continue;
        const rk = countById.get(y) ?? BIG;
        const ck = countById.get(board.h + x) ?? BIG;
        scored.push({ idx, key: rk * ck });
      }
    }
    scored.sort((a, b) => a.key - b.key || a.idx - b.idx);
    const cand: number[] = scored.slice(0, cfg.tProbe).map((s) => s.idx);
    if (cand.length === 0) return 0;
    let fixedAny = false;
    for (const idx of cand) {
      if (board.cells[idx] !== UNKNOWN) continue;
      if (probeCtx.cap <= 0 || meter.pool - cfg.reserve <= 0) return 2;
      const cp = board.checkpoint();
      const savedFlag = board.atFixpoint;
      let contraB = false, contraW = false;
      let okB = false, okW = false;
      for (const val of [BLACK, WHITE]) {
        const trial = new SubCtx(probeCtx, cTrial);
        if (!trial.charge(16)) { trial.settle(); return 2; }
        if (!trial.chargeWrite()) { trial.settle(); return 2; }
        board.write(idx, val);
        const [rl, cl] = cellLineCross(board, idx);
        const r = propagate(board, meter, trial, false, [rl, cl]);
        if (r === 0) {
          // Snapshot before rollback. A budget-out (2) snapshot would
          // still be sound, but E6 only trusts completed trials.
          if (val === BLACK) { snapB.set(board.cells); okB = true; }
          else { snapW.set(board.cells); okW = true; }
        }
        trial.settle();
        board.rollback(cp, meter);
        board.atFixpoint = savedFlag;
        if (r === 1) { if (val === BLACK) contraB = true; else contraW = true; }
      }
      if (contraB && contraW) return 1;
      if (contraB || contraW) {
        const fixVal = contraB ? WHITE : BLACK;
        const fixCtx = new SubCtx(probeCtx, cTrial);
        if (!fixCtx.chargeWrite()) { fixCtx.settle(); return 2; }
        board.write(idx, fixVal);
        const [rl, cl] = cellLineCross(board, idx);
        const r = propagate(board, meter, fixCtx, false, [rl, cl]);
        fixCtx.settle();
        if (r === 1) return 1;
        if (r === 2) return 2;
        fixedAny = true;
      }
      if (PROBE_COMMON && okB && okW) {
        // Neither assumption contradicted, but cells the two completed
        // trials agree on are entailed outright. Adopt them for real
        // and propagate once from their crossed lines.
        const fixCtx = new SubCtx(probeCtx, cTrial);
        const seedSet = new Set<number>();
        let ok = fixCtx.charge(board.cells.length); // snapshot scan fee
        if (ok) {
          for (let i = 0; i < board.cells.length; i++) {
            if (board.cells[i] !== UNKNOWN) continue;
            const v = snapB[i];
            if (v === UNKNOWN || v !== snapW[i]) continue;
            if (!fixCtx.chargeWrite()) { ok = false; break; }
            board.write(i, v);
            const [rl, cl] = cellLineCross(board, i);
            seedSet.add(rl); seedSet.add(cl);
          }
        }
        if (!ok) {
          // Partial adoption is sound (every written cell is entailed)
          // but unpropagated; clear the fixpoint flag and stop.
          board.atFixpoint = false;
          fixCtx.settle();
          return 2;
        }
        if (seedSet.size > 0) {
          const r = propagate(board, meter, fixCtx, false, [...seedSet]);
          fixCtx.settle();
          if (r === 1) return 1;
          if (r === 2) return 2;
          fixedAny = true;
        } else {
          fixCtx.settle();
        }
      }
    }
    if (!fixedAny) return 0;
  }
  return 0;
}

// ----------------------------------------------------------------- search
function nodeBudgetOf(cfg: BandCfg, cells: number): number {
  return 512 + Math.floor(cfg.cProp / 7) + cfg.eNode + cfg.xNode + 3 * cells + 3 * cells;
}
function poolTotalOf(cfg: BandCfg, cells: number): number {
  return cfg.cProp + cfg.xCount + cfg.pProbe + cfg.nodes * nodeBudgetOf(cfg, cells) + cfg.reserve;
}

// Verify a complete board against all clues (exact run-length match).
function verify(board: Board): boolean {
  const check = (cells: number[], clue: number[]): boolean => {
    const runs: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === BLACK) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
    return true;
  };
  const buf: number[] = [];
  for (let y = 0; y < board.h; y++) {
    buf.length = 0;
    for (let x = 0; x < board.w; x++) buf.push(board.cells[y * board.w + x]);
    if (!check(buf, board.rowClues[y])) return false;
  }
  for (let x = 0; x < board.w; x++) {
    buf.length = 0;
    for (let y = 0; y < board.h; y++) buf.push(board.cells[y * board.w + x]);
    if (!check(buf, board.colClues[x])) return false;
  }
  return true;
}

function countUnknown(board: Board): number {
  let n = 0;
  for (let i = 0; i < board.cells.length; i++) if (board.cells[i] === UNKNOWN) n++;
  return n;
}

// DFS over branch cells. The search draws every charge from one slice
// context whose cap is exactly the plan's search share
// (nodes x node budget), so the section 2.3 envelope is unchanged:
// nodes are governed by the pool, not by a fixed count. Returns
// 0 = solved, 1 = contradiction (backtrack), 2 = budget exhausted.
class Searcher {
  board: Board; meter: Meter; cfg: BandCfg;
  slice: Ctx; nodesUsed = 0;
  lineBuf: Int8Array; unkCount: Int32Array;
  constructor(board: Board, meter: Meter, cfg: BandCfg) {
    this.board = board; this.meter = meter; this.cfg = cfg;
    this.slice = new Ctx(meter, cfg.nodes * nodeBudgetOf(cfg, board.cells.length), cfg.reserve);
    this.lineBuf = new Int8Array(Math.max(board.w, board.h));
    this.unkCount = new Int32Array(board.h + board.w);
  }
  run(): number {
    if (countUnknown(this.board) === 0) return verify(this.board) ? 0 : 1;
    return this.dfs(0);
  }
  // Run one branch child under its own share of the remaining slice
  // (E5). Every draw inside fn — propagation sub-contexts, branch
  // scans, the recursive dfs charges — parents onto the child context,
  // so a child that runs dry returns 2 without starving its siblings;
  // the child's actual spend is then settled back into the real slice.
  // E0–E4 had no split: the first child's subtree ate the whole slice
  // and the remaining starts / placements were never tried.
  withShare(share: number, fn: () => number): number {
    const parent = this.slice;
    const child = new SubCtx(parent, Math.max(0, Math.min(share, parent.cap)));
    this.slice = child;
    const r = fn();
    this.slice = parent;
    child.settle();
    return r;
  }
  // Iterate branch children. With split on, each child gets an equal
  // share of the remaining slice (unspent rolls forward) and a child
  // that runs dry (2) does not end the loop. With split off, children
  // draw on the slice directly and a 2 aborts the loop (E0–E4
  // behaviour). Returns 0 = a child solved, 1 = every child
  // contradicted, 2 = budget exhausted.
  branchLoop(K: number, split: boolean, tryChild: (i: number) => number): number {
    let anyBudget = false;
    for (let i = 0; i < K; i++) {
      if (!split) {
        const r = tryChild(i);
        if (r === 0) return 0;
        if (r === 2) return 2;
        continue;
      }
      const share = Math.floor(this.slice.cap / (K - i));
      const r = this.withShare(share, () => tryChild(i));
      if (r === 0) return 0;
      if (r === 2) anyBudget = true;
      if (this.slice.cap <= 0) break;
    }
    return anyBudget ? 2 : 1;
  }
  // Pick a branch cell: an unknown cell on the line with the fewest
  // unknown cells (ties: more clue mass, then lowest line id), first
  // unknown cell of that line in scan order.
  pickCell(): number {
    const board = this.board;
    const nLines = board.h + board.w;
    let bestId = -1, bestUnk = Infinity, bestMass = -1;
    for (let id = 0; id < nLines; id++) {
      const len = lineLen(board, id);
      getLine(board, id, this.lineBuf);
      let unk = 0;
      for (let p = 0; p < len; p++) if (this.lineBuf[p] === UNKNOWN) unk++;
      this.unkCount[id] = unk;
      if (unk === 0) continue;
      let mass = 0;
      for (const b of lineClues(board, id)) mass += b;
      if (unk < bestUnk || (unk === bestUnk && mass > bestMass)) {
        bestUnk = unk; bestMass = mass; bestId = id;
      }
    }
    if (bestId < 0) return -1;
    const len = lineLen(board, bestId);
    getLine(board, bestId, this.lineBuf);
    for (let p = 0; p < len; p++) {
      if (this.lineBuf[p] === UNKNOWN) {
        return bestId < board.h ? bestId * board.w + p : p * board.w + (bestId - board.h);
      }
    }
    return -1;
  }
  // Find the line with the fewest remaining placements in [2, 8]
  // (MRV; ties broken by most unknown cells). Counts are capped at 8,
  // so a line with more placements is never enumerated. Returns null
  // when no such line exists or the scan budget runs out. All charges
  // go through the search slice, so the scan stays inside the budget.
  pickLineBranch(): { id: number; count: number } | null {
    const board = this.board;
    const nLines = board.h + board.w;
    const scanCtx = new SubCtx(this.slice, 2000000);
    let bestId = -1, bestCount = Infinity, bestUnk = -1;
    for (let id = 0; id < nLines; id++) {
      const len = lineLen(board, id);
      getLine(board, id, this.lineBuf);
      let unk = 0;
      for (let p = 0; p < len; p++) if (this.lineBuf[p] === UNKNOWN) unk++;
      if (unk === 0) continue;
      const n = countPlacements(this.lineBuf.subarray(0, len), lineClues(board, id), scanCtx, 8);
      if (n < 2 || n > 8) continue;
      if (n < bestCount || (n === bestCount && unk > bestUnk)) {
        bestCount = n; bestUnk = unk; bestId = id;
      }
    }
    scanCtx.settle();
    if (bestId < 0) return null;
    return { id: bestId, count: bestCount };
  }
  // Branch on a whole-line placement list. Each placement runs under
  // its own equal share of the remaining slice (unspent share rolls
  // forward), so one placement's subtree cannot starve the others.
  // Returns 0 = solved, 1 = every placement contradicted,
  // 2 = slice exhausted across the shares.
  branchLine(id: number, placements: Int8Array[], depth: number): number {
    return this.branchLoop(placements.length, SPLIT_LINE,
      (i) => this.tryLinePlacement(id, placements[i], depth));
  }
  // One placement of branchLine: apply it as one batch of writes,
  // propagate from the branch line plus every crossed perpendicular
  // line, and recurse. 0 = solved, 1 = contradicted,
  // 2 = this child's share ran out (siblings may still be tried).
  tryLinePlacement(id: number, pl: Int8Array, depth: number): number {
    const board = this.board, meter = this.meter, cfg = this.cfg;
    const len = lineLen(board, id);
    const cp = board.checkpoint();
    const savedFlag = board.atFixpoint;
    const branchCtx = new SubCtx(this.slice, cTrialOf(cfg));
    const seedSet = new Set<number>([id]);
    let ok = true;
    for (let p = 0; p < len; p++) {
      const idx = id < board.h ? id * board.w + p : p * board.w + (id - board.h);
      if (board.cells[idx] !== UNKNOWN) continue;
      if (!branchCtx.chargeWrite()) { ok = false; break; }
      board.write(idx, pl[p]);
      const [rl, cl] = cellLineCross(board, idx);
      seedSet.add(rl); seedSet.add(cl);
    }
    if (!ok) { branchCtx.settle(); board.rollback(cp, meter); board.atFixpoint = savedFlag; return 2; }
    const r = propagate(board, meter, branchCtx, false, [...seedSet]);
    branchCtx.settle();
    if (r === 1) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1; }
    if (r === 2) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 2; }
    if (countUnknown(board) === 0) {
      if (verify(board)) return 0;
      board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1;
    }
    const sub = this.dfs(depth + 1);
    if (sub === 0) return 0;
    board.rollback(cp, meter); board.atFixpoint = savedFlag;
    return sub === 2 ? 2 : 1;
  }
  // Find the block with the fewest feasible start positions in [2, 8]
  // (ties: most unknown cells on its line, then lowest line id). The
  // scan is charged through a capped sub-context so it stays inside
  // the search budget; if the scan runs out, the best block found so
  // far is used, or null when none was found. Returns null when no
  // line has a block with 2..8 starts.
  pickBlockBranch(): { id: number; block: number; starts: number[] } | null {
    const board = this.board;
    const nLines = board.h + board.w;
    const scanCtx = new SubCtx(this.slice, 2000000);
    let bestId = -1, bestBlock = -1, bestStarts: number[] = [], bestUnk = -1;
    for (let id = 0; id < nLines; id++) {
      const len = lineLen(board, id);
      getLine(board, id, this.lineBuf);
      let unk = 0;
      for (let p = 0; p < len; p++) if (this.lineBuf[p] === UNKNOWN) unk++;
      if (unk === 0) continue;
      const lineCopy = Int8Array.from(this.lineBuf.subarray(0, len));
      const starts = blockStarts(lineCopy, lineClues(board, id), scanCtx);
      if (starts === null) break; // scan budget out: keep best so far
      for (let b = 0; b < starts.length; b++) {
        const st = starts[b];
        if (st.length < 2 || st.length > 8) continue;
        if (bestId < 0 || st.length < bestStarts.length ||
            (st.length === bestStarts.length && unk > bestUnk)) {
          bestId = id; bestBlock = b; bestStarts = st; bestUnk = unk;
        }
      }
    }
    scanCtx.settle();
    if (bestId < 0) return null;
    return { id: bestId, block: bestBlock, starts: bestStarts };
  }
  // Branch on the start position of one block. Each start runs under
  // its own equal share of the remaining slice (unspent share rolls
  // forward), so the first start's subtree cannot eat the budget of
  // the others — the E4 failure mode. Returns 0 = solved,
  // 1 = every start contradicted, 2 = slice exhausted across shares.
  branchBlock(sel: { id: number; block: number; starts: number[] }, depth: number): number {
    return this.branchLoop(sel.starts.length, SPLIT_BLOCK,
      (i) => this.tryBlockStart(sel, sel.starts[i], depth));
  }
  // One start of branchBlock: fix the block's cells BLACK and the
  // flanking cells WHITE, propagate the branch line with a
  // start-position constraint (so the run is pinned to this block, not
  // merely to cells of the right length), and recurse.
  // 0 = solved, 1 = contradicted, 2 = this child's share ran out.
  tryBlockStart(sel: { id: number; block: number; starts: number[] }, s: number, depth: number): number {
    const board = this.board, meter = this.meter, cfg = this.cfg;
    const blocks = lineClues(board, sel.id);
    const blen = blocks[sel.block];
    const len = lineLen(board, sel.id);
    const cp = board.checkpoint();
    const savedFlag = board.atFixpoint;
    const branchCtx = new SubCtx(this.slice, cTrialOf(cfg));
    const seedSet = new Set<number>([sel.id]);
    let ok = true, contra = false;
    // Fix one cell; a cell already fixed to the opposite value means
    // this start is infeasible (should not happen: the start list
    // came from the same automaton), a same value needs no write.
    const fix = (p: number, val: number): void => {
      if (!ok || contra) return;
      const idx = sel.id < board.h ? sel.id * board.w + p : p * board.w + (sel.id - board.h);
      const cur = board.cells[idx];
      if (cur !== UNKNOWN) { if (cur !== val) contra = true; return; }
      if (!branchCtx.chargeWrite()) { ok = false; return; }
      board.write(idx, val);
      const [rl, cl] = cellLineCross(board, idx);
      seedSet.add(rl); seedSet.add(cl);
    };
    if (s > 0) fix(s - 1, WHITE);
    for (let p = s; p < s + blen; p++) fix(p, BLACK);
    if (s + blen < len) fix(s + blen, WHITE);
    if (contra) { branchCtx.settle(); board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1; }
    if (!ok) { branchCtx.settle(); board.rollback(cp, meter); board.atFixpoint = savedFlag; return 2; }
    const r = propagate(board, meter, branchCtx, false, [...seedSet],
      { id: sel.id, block: sel.block, start: s });
    branchCtx.settle();
    if (r === 1) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1; }
    if (r === 2) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 2; }
    if (countUnknown(board) === 0) {
      if (verify(board)) return 0;
      board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1;
    }
    const sub = this.dfs(depth + 1);
    if (sub === 0) return 0;
    board.rollback(cp, meter); board.atFixpoint = savedFlag;
    return sub === 2 ? 2 : 1;
  }
  dfs(depth: number): number {
    const board = this.board, meter = this.meter, cfg = this.cfg;
    if (depth > 3000) return 2;
    this.nodesUsed++;
    if (!this.slice.charge(512 + 3 * board.cells.length)) return 2;
    // Block branching (E5: repeated, not root-only): a block with
    // 2..8 feasible start positions is the foothold line branching
    // cannot make at a fixpoint, and one block decision alone does
    // not cascade (E4 measured 38 cells on large, 5 on a mid
    // probe-resistant board), so the branching must repeat at deeper
    // fixpoints to accumulate decisions. Gates keep it affordable:
    // depth <= 10 and enough slice left to pay the scan (<= 2M units)
    // plus a meaningful child share. With per-child slice splitting
    // (withShare), a run-dry child no longer ends the whole branch.
    if (BLOCK_BRANCH && depth <= BLOCK_MAX_DEPTH && this.slice.cap >= 6000000) {
      const bb = this.pickBlockBranch();
      if (bb !== null) {
        const r = this.branchBlock(bb, depth);
        if (r === 0 || r === 2) return r;
        // r === 1: every start contradicted. The enumeration should be
        // complete, so this would mean no solution exists; fall through
        // to line/cell branching rather than trusting the new mechanism.
      }
    }
    // Line branching first: a line with 2..8 placements fixes a whole
    // line at once, far more than one cell. Falls back to cell
    // branching when no such line exists or enumeration fails.
    const lb = this.pickLineBranch();
    if (lb !== null) {
      const enumCtx = new SubCtx(this.slice, 1000000);
      const len = lineLen(board, lb.id);
      getLine(board, lb.id, this.lineBuf);
      const lineCopy = Int8Array.from(this.lineBuf.subarray(0, len));
      const placements = enumeratePlacements(lineCopy, lineClues(board, lb.id), enumCtx, 8);
      enumCtx.settle();
      if (placements !== null && placements.length >= 2 && placements.length <= 8) {
        const r = this.branchLine(lb.id, placements, depth);
        if (r !== 1) return r;
        return 1; // every placement contradicted: this node is dead
      }
    }
    const idx = this.pickCell();
    if (idx < 0) return verify(board) ? 0 : 1;
    // Side order: the value with more placements on the cell's row first.
    const y = Math.floor(idx / board.w);
    getLine(board, y, this.lineBuf);
    const rowLine = Int8Array.from(this.lineBuf.subarray(0, board.w));
    const posInRow = idx - y * board.w;
    const cntCtx = new SubCtx(this.slice, cfg.xNode);
    rowLine[posInRow] = BLACK;
    const nB = countPlacements(rowLine, board.rowClues[y], cntCtx, 1000000);
    rowLine[posInRow] = WHITE;
    const nW = countPlacements(rowLine, board.rowClues[y], cntCtx, 1000000);
    cntCtx.settle();
    const order = nB >= nW ? [BLACK, WHITE] : [WHITE, BLACK];
    return this.branchLoop(order.length, SPLIT_CELL,
      (i) => this.tryCellValue(idx, order[i], depth));
  }
  // One side of the dfs cell branch: write the value, propagate from
  // the crossed lines, and recurse. 0 = solved, 1 = contradicted,
  // 2 = this child's share ran out (the other side may still be tried).
  tryCellValue(idx: number, val: number, depth: number): number {
    const board = this.board, meter = this.meter, cfg = this.cfg;
    const cp = board.checkpoint();
    const savedFlag = board.atFixpoint;
    const branchCtx = new SubCtx(this.slice, cTrialOf(cfg));
    if (!branchCtx.chargeWrite()) { branchCtx.settle(); return 2; }
    board.write(idx, val);
    const [rl, cl] = cellLineCross(board, idx);
    const r = propagate(board, meter, branchCtx, false, [rl, cl]);
    branchCtx.settle();
    if (r === 1) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1; }
    if (r === 2) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 2; }
    if (countUnknown(board) === 0) {
      if (verify(board)) return 0;
      board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1;
    }
    const sub = this.dfs(depth + 1);
    if (sub === 0) return 0;
    board.rollback(cp, meter); board.atFixpoint = savedFlag;
    return sub === 2 ? 2 : 1;
  }
}

// ---------------------------------------------------------------- sprint
// E8: greedy deep descent (GPT knowledge consult: Plod & Sprint). The
// plod search spends ~23ms per node on scans and heavyweight trials
// and dies at ~278 nodes with 87% of the board still unknown
// (measured set01/i005: min residual 1724 of 1974, max depth 19).
// Sprint nodes are cheap: no line/block scans, the cell is chosen by
// known-density of its two lines, one-cell writes with a small
// propagation cap, chronological backtracking. Solutions need not be
// unique and the generated boards are loose, so a fast deep dive is
// the right shape where plod is not.
const SPRINT = false;
const SPRINT_BUDGET: number[] = [0, 0, 150000000, 0];
const SPRINT_NODE_CAP = 1000000;

class Sprinter {
  board: Board; meter: Meter; cfg: BandCfg; ctx: Ctx;
  constructor(board: Board, meter: Meter, cfg: BandCfg, budget: number) {
    this.board = board; this.meter = meter; this.cfg = cfg;
    this.ctx = new Ctx(meter, budget, cfg.reserve);
  }
  run(): number {
    if (countUnknown(this.board) === 0) return verify(this.board) ? 0 : 1;
    return this.dive();
  }
  // Unknown cell whose row + column carry the most known cells (the
  // most constrained crossing), computed in O(cells) with no DP.
  pickCell(): number {
    const board = this.board;
    const rowKnown = new Int32Array(board.h);
    const colKnown = new Int32Array(board.w);
    for (let y = 0; y < board.h; y++) {
      for (let x = 0; x < board.w; x++) {
        if (board.cells[y * board.w + x] !== UNKNOWN) { rowKnown[y]++; colKnown[x]++; }
      }
    }
    let best = -1, bestScore = -1;
    for (let y = 0; y < board.h; y++) {
      for (let x = 0; x < board.w; x++) {
        const idx = y * board.w + x;
        if (board.cells[idx] !== UNKNOWN) continue;
        const s = rowKnown[y] * board.w + colKnown[x] * board.h;
        if (s > bestScore) { bestScore = s; best = idx; }
      }
    }
    return best;
  }
  dive(): number {
    const board = this.board, cfg = this.cfg;
    if (!this.ctx.charge(256)) return 2;
    const idx = this.pickCell();
    if (idx < 0) return verify(board) ? 0 : 1;
    // Value order: the value with more placements on the cell's row.
    const y = Math.floor(idx / board.w);
    const lineBuf = new Int8Array(board.w);
    getLine(board, y, lineBuf);
    const posInRow = idx - y * board.w;
    const cntCtx = new SubCtx(this.ctx, cfg.xNode);
    lineBuf[posInRow] = BLACK;
    const nB = countPlacements(lineBuf, board.rowClues[y], cntCtx, 1000000);
    lineBuf[posInRow] = WHITE;
    const nW = countPlacements(lineBuf, board.rowClues[y], cntCtx, 1000000);
    cntCtx.settle();
    const order = nB >= nW ? [BLACK, WHITE] : [WHITE, BLACK];
    let anyBudget = false;
    for (const val of order) {
      const r = this.tryValue(idx, val);
      if (r === 0) return 0;
      if (r === 2) anyBudget = true;
      if (this.ctx.cap <= 0) break;
    }
    return anyBudget ? 2 : 1;
  }
  // One side of a sprint decision: write, propagate from the crossed
  // lines under a small cap, and dive deeper. Any failure rolls the
  // board back to the decision point, so a failed sprint leaves the
  // board exactly as the plod phases left it.
  tryValue(idx: number, val: number): number {
    const board = this.board, meter = this.meter;
    const cp = board.checkpoint();
    const savedFlag = board.atFixpoint;
    const branchCtx = new SubCtx(this.ctx, SPRINT_NODE_CAP);
    if (!branchCtx.chargeWrite()) { branchCtx.settle(); return 2; }
    board.write(idx, val);
    const [rl, cl] = cellLineCross(board, idx);
    const r = propagate(board, meter, branchCtx, false, [rl, cl]);
    branchCtx.settle();
    if (r === 1) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1; }
    if (r === 2) { board.rollback(cp, meter); board.atFixpoint = savedFlag; return 2; }
    if (countUnknown(board) === 0) {
      if (verify(board)) return 0;
      board.rollback(cp, meter); board.atFixpoint = savedFlag; return 1;
    }
    const sub = this.dive();
    if (sub === 0) return 0;
    board.rollback(cp, meter); board.atFixpoint = savedFlag;
    return sub === 2 ? 2 : 1;
  }
}

// ------------------------------------------------------------ solve + main
function solvePuzzle(board: Board, dbg?: { phase: string; t: number; unk: number }[]): void {
  const cfg = BANDS[bandOf(board.w, board.h)];
  const meter = new Meter(poolTotalOf(cfg, board.cells.length));
  const mark = (phase: string) => { if (dbg) dbg.push({ phase, t: Date.now(), unk: countUnknown(board) }); };
  mark("start");
  const initCtx = new Ctx(meter, cfg.cProp, cfg.reserve);
  const r0 = propagate(board, meter, initCtx, true, null);
  mark("init");
  if (r0 === 1) return; // contradictory input: leave board, output as-is
  if (countUnknown(board) > 0) {
    const rp = probe(board, meter, cfg);
    mark("probe");
    if (rp === 1) return;
  }
  if (countUnknown(board) > 0 && !SAFETY_NET && cfg.nodes > 0) {
    new Searcher(board, meter, cfg).run();
    mark("search");
  }
  if (SPRINT && countUnknown(board) > 0) {
    const budget = SPRINT_BUDGET[bandOf(board.w, board.h)];
    if (budget > 0) {
      new Sprinter(board, meter, cfg, budget).run();
      mark("sprint");
    }
  }
  if (dbg) (solvePuzzle as { lastPool?: number }).lastPool = meter.pool;
}

function parsePuzzle(text: string): Board {
  const lines = text.split("\n");
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s: string | undefined): number[] => {
    if (s === undefined) return [];
    const t = s.trim();
    if (t === "") return [];
    return t.split(/\s+/).map(Number).filter((n) => n > 0);
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < h; y++) rowClues.push(parseClue(lines[1 + y]));
  const colClues: number[][] = [];
  for (let x = 0; x < w; x++) colClues.push(parseClue(lines[1 + h + x]));
  return new Board(w, h, rowClues, colClues);
}

function gridText(board: Board): string {
  const rows: string[] = [];
  for (let y = 0; y < board.h; y++) {
    let s = "";
    for (let x = 0; x < board.w; x++) s += board.cells[y * board.w + x] === BLACK ? "#" : ".";
    rows.push(s);
  }
  return rows.join("\n") + "\n";
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
for (const id of readdirSync(INPUT_DIR).sort()) {
  const board = parsePuzzle(readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8"));
  solvePuzzle(board);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, "solution.txt"), gridText(board));
}
