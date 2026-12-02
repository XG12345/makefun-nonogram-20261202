import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

function solve(width, height, clues, budget, seed, weighted) {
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
      odds[p + 1] = odds[p] * (weighted && !value ? Math.max(0.2, Math.min(5, belief / (1 - belief))) : 1);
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
        probabilities[cell] = Math.max(1e-9, Math.min(1 - 1e-9, on / (on + off)));
      }
    }
    return true;
  }

  function propagate() {
    for (let q = 0; q < queue.length; q++) {
      const i = queue[q];
      pending[i] = 0;
      if (!line(i)) {
        for (let j = q + 1; j < queue.length; j++) pending[queue[j]] = 0;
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

  function search() {
    if (!propagate()) return false;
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
      const weight = Math.max(on, off) + (seed ? ((Math.imul(cell + 1, seed) >>> 0) / 2 ** 32) * 0.08 : 0);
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

  for (let i = 0; i < lineCount; i++) enqueue(i);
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
for (const [limit, seed, weighted] of [[2_000_000, 0, false], [24_000_000, 0, true], [25_000_000, 0, false], [25_000_000, 0x9e3779b9, true]]) {
  for (const puzzle of puzzles) {
    if (!puzzle.board) {
      const { width, height, clues } = puzzle;
      puzzle.board = solve(width, height, clues, { left: limit }, seed, weighted);
    }
  }
}
for (const { id, width, height, board } of puzzles) {
  const grid = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += board?.[y * width + x] === 1 ? '#' : '.';
    grid.push(row);
  }
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), grid.join('\n') + '\n');
}
