import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function solve(width, height, clues, budget, seed, weighted, sweeps = 0, mode) {
  const frontier = mode === 'frontier';
  const [oddsLimit, decay, initialPasses, laterPasses] = {
    belief: [20, 0, 28, 5],
    tempered: [20, 0.4, 28, 5],
    frontier: [12, 0.55, 40, 6],
  }[mode] ?? [5, 0, 3, 3];
  const size = width * height;
  const lineCount = width + height;
  const board = new Int8Array(size);
  const rows = new Float64Array(size);
  const cols = new Float64Array(size);
  const trail = [];
  const pending = new Uint8Array(lineCount);
  const queue = [];
  const side = Math.max(width, height) + 2;
  const forward = new Float64Array(side * side);
  const backward = new Float64Array(side * side);
  const difference = new Float64Array(side);
  const odds = new Float64Array(side);
  const canEmpty = new Uint8Array(side);
  const fillEnd = new Uint8Array(side);
  const full = new Int16Array(side);
  const empty = new Int16Array(side);
  const lines = clues.map((runs, i) => {
    const cells = i < height
      ? Array.from({ length: width }, (_, x) => i * width + x)
      : Array.from({ length: height }, (_, y) => y * width + i - height);
    const first = [0];
    for (const run of runs) first.push(first.at(-1) + run + 1);
    return { runs, cells, stride: cells.length + 2, first, slack: cells.length + 1 - first.at(-1) };
  });
  const enqueue = i => {
    if (!pending[i]) {
      pending[i] = 1;
      queue.push(i);
    }
  };
  const set = (cell, value, source) => {
    board[cell] = value;
    trail.push(cell);
    const y = Math.floor(cell / width);
    const x = height + cell % width;
    if (source !== y) enqueue(y);
    if (source !== x) enqueue(x);
  };

  // Each DP path either skips an empty cell or places a run plus its separator.
  // A virtual empty cell after the line makes the last separator uniform.
  function line(i) {
    const { runs, cells, stride, first, slack } = lines[i];
    const n = cells.length + 1;
    const k = runs.length;
    budget.left -= (k + 1) * (slack + 1) + n;
    if (budget.left < 0) return false;
    const probabilities = i < height ? rows : cols;
    const incoming = i < height ? cols : rows;
    canEmpty.fill(0);
    fillEnd.fill(0);
    odds[0] = 1;
    difference.fill(0, 0, n + 1);
    for (let p = 0; p < n; p++) {
      const value = board[cells[p]] || 0;
      const belief = incoming[cells[p]] || 0.5;
      odds[p + 1] = odds[p] * (weighted && !value ? Math.max(1 / oddsLimit, Math.min(oddsLimit, belief / (1 - belief))) : 1);
      full[p + 1] = full[p] + (value === 1);
      empty[p + 1] = empty[p] + (value === -1);
    }
    for (let j = 0; j <= k; j++) {
      const base = j * stride;
      const start = first[j];
      const end = start + slack;
      const run = runs[j - 1];
      for (let p = start; p <= end; p++) {
        let count = j === 0 && p === 0 ? 1 : 0;
        if (p > start && full[p] === full[p - 1]) count += forward[base + p - 1];
        if (j && full[p] === full[p - 1] && empty[p - 1] === empty[p - 1 - run]) {
          count += forward[base - stride + p - 1 - run] * (odds[p - 1] / odds[p - 1 - run]);
        }
        forward[base + p] = count;
      }
    }
    const total = forward[k * stride + n];
    if (!total) return false;
    for (let j = k; j >= 0; j--) {
      const base = j * stride;
      const start = first[j];
      const end = start + slack;
      const run = runs[j];
      for (let p = end; p >= start; p--) {
        let count = j === k && p === n ? 1 : 0;
        const prefix = forward[base + p];
        if (p < end && full[p + 1] === full[p]) {
          const suffix = backward[base + p + 1];
          count += suffix;
          if (prefix && suffix) canEmpty[p] = 1;
        }
        if (j < k && empty[p + run] === empty[p] && full[p + run + 1] === full[p + run]) {
          const suffix = backward[base + stride + p + run + 1];
          const weight = odds[p + run] / odds[p];
          count += suffix * weight;
          const ways = prefix * suffix * weight;
          if (ways) {
            fillEnd[p] = Math.max(fillEnd[p], p + run);
            canEmpty[p + run] = 1;
          }
          difference[p] += ways;
          difference[p + run] -= ways;
        }
        backward[base + p] = count;
      }
    }
    // Boolean support determines forced cells. Weighted counts only order guesses.
    let filled = 0;
    let end = 0;
    for (let p = 0; p < n - 1; p++) {
      filled += difference[p];
      end = Math.max(end, fillEnd[p]);
      const cell = cells[p];
      if (board[cell]) continue;
      if (end <= p || !canEmpty[p]) {
        set(cell, end > p ? 1 : -1, i);
      } else {
        // Remove the incoming weight to send only this line's evidence back.
        const on = Math.max(0, Math.min(total, filled));
        const off = (total - on) * (odds[p + 1] / odds[p]);
        const estimate = Math.max(1e-9, Math.min(1 - 1e-9, on / (on + off)));
        probabilities[cell] = decay ? decay * (probabilities[cell] || 0.5) + (frontier ? 0.45 : 0.6) * estimate : estimate;
      }
    }
    return true;
  }

  function propagate() {
    for (const i of queue) {
      pending[i] = 0;
      if (!line(i)) {
        pending.fill(0);
        queue.length = 0;
        return false;
      }
    }
    queue.length = 0;
    return true;
  }

  function undo(mark) {
    while (trail.length > mark) {
      const cell = trail.pop();
      board[cell] = 0;
      enqueue(Math.floor(cell / width));
      enqueue(height + cell % width);
    }
  }

  // Refresh estimates across perpendicular lines at fixed search-node intervals.
  let decisions = 0;
  function search() {
    if (!propagate()) return false;
    if (sweeps && decisions++ % sweeps === 0) {
      const passes = decisions === 1 ? initialPasses : laterPasses;
      for (let pass = 0; pass < passes; pass++) {
        for (let i = 0; i < lineCount; i++) enqueue(i);
        if (!propagate()) return false;
      }
    }
    if (trail.length === size) return true;
    budget.left -= size;
    if (budget.left < 0) return false;
    let best = -1;
    let priority = -1;
    let preferred = 1;
    for (let cell = 0; cell < size; cell++) {
      if (board[cell]) continue;
      const a = rows[cell];
      const b = cols[cell];
      const on = a * b;
      const off = (1 - a) * (1 - b);
      const confidence = mode === 'raw' ? Math.max(on, off) : Math.abs(on - off) / (on + off);
      const perturbation = seed ? ((Math.imul(cell + 1, seed) >>> 0) / 2 ** 32) * 0.08 : 0;
      let weight = confidence + perturbation;
      if (frontier) {
        const x = cell % width;
        const neighbors = Number(x === 0 || !!board[cell - 1]) + Number(x + 1 === width || !!board[cell + 1])
          + Number(cell < width || !!board[cell - width]) + Number(cell >= size - width || !!board[cell + width]);
        weight += neighbors * 0.007;
      }
      if (weight > priority) {
        best = cell;
        priority = weight;
        preferred = on > off ? 1 : -1;
      }
    }
    const mark = trail.length;
    set(best, preferred, -1);
    if (search()) return true;
    if (budget.left < 0) return false;
    undo(mark);
    set(best, -preferred, -1);
    return search();
  }

  for (let i = 0; i < lineCount; i++) enqueue(mode === 'reverse' ? lineCount - 1 - i : i);
  return search() ? board : null;
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const puzzles = readdirSync(input).sort().map(id => {
  const [size, ...lines] = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').trim().split(/\r?\n/);
  const [width, height] = size.trim().split(/\s+/).map(Number);
  const clues = lines.map(line => line.trim().split(/\s+/).map(Number).filter(Boolean));
  return { id, width, height, clues, board: null };
});

// Try the full set cheaply before spending more work on unresolved puzzles.
let retryBudget = 300_000_000;
for (const [millions, seed, sweeps, mode] of [
  [2, 0, 0, 'unweighted'],
  [18, 0, 16],
  [18, 0x9e3779b9],
  [18, 0x85ebca6b, 16],
  [24, 0, 8, 'belief'],
  [18, 0x27d4eb2f, 16, 'belief'],
  [24, 0, 8, 'tempered'],
  [18, 0x27d4eb2f, 16, 'tempered'],
  // Retry unresolved puzzles with different traversal or branching order.
  [16, 0, 8, 'reverse'],
  [16, 0xc2b2ae35, 16, 'reverse'],
  [16, 0x9e3779b9, 16, 'raw'],
  [32, 0, 12, 'frontier'],
  [28, 0x165667b1, 12, 'frontier'],
]) {
  for (const puzzle of puzzles) {
    if (puzzle.board) continue;
    const limit = millions * 1e6;
    const { width, height, clues } = puzzle;
    const shared = mode && mode !== 'unweighted';
    const allowance = shared ? Math.min(limit, retryBudget) : limit;
    if (allowance <= 0) continue;
    const budget = { left: allowance };
    puzzle.board = solve(width, height, clues, budget, seed, mode !== 'unweighted', sweeps, mode);
    if (shared) retryBudget -= allowance - Math.max(0, budget.left);
  }
}
for (const { id, width, height, board } of puzzles) {
  const grid = Array.from({ length: height }, (_, y) =>
    Array.from({ length: width }, (_, x) => board?.[y * width + x] === 1 ? '#' : '.').join(''));
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), grid.join('\n') + '\n');
}
