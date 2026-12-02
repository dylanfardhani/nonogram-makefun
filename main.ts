// Exact line DP, near-certain probes, then probability-ordered search.
// Erasable TypeScript for Node 22. Deterministic: fixed work budget, no clock, no Math.random.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const MAXN = 80;
const MAXK = 48;
const WAYCAP = 1e12;
const NODE_BUDGET = 12_000;
const STRIDE_MAX = (MAXN + 1) * (MAXK + 1);

const ways = new Float64Array(STRIDE_MAX);
const good = new Uint8Array(STRIDE_MAX);
const bwd = new Float64Array(STRIDE_MAX);
const badPref = new Int16Array(MAXN + 1);
const diff = new Int16Array(MAXN + 1);
const fdiff = new Float64Array(MAXN + 1);
const canE = new Uint8Array(MAXN);
const scratch = new Int8Array(MAXN);
const keyBuf = new Uint8Array(MAXN);
const lastProb = new Float64Array(MAXN);
let wantProb = false;

type Hit = { d: Int8Array; w: number; p: Float32Array };

function clueKey(n: number): string {
  return Buffer.from(keyBuf.buffer, keyBuf.byteOffset, n).toString('latin1');
}

function setKnownProbs(n: number): void {
  for (let i = 0; i < n; i++) lastProb[i] = scratch[i] === 1 ? 1 : 0;
}

/** Settle one line in scratch[0,n). -1 contradiction, else capped solution count. Fills lastProb. */
function settle(n: number, clues: Int16Array, off: number, k: number): number {
  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (scratch[i] === 1) return -1;
      scratch[i] = -1;
    }
    setKnownProbs(n);
    return 1;
  }
  let sum = 0;
  for (let j = 0; j < k; j++) sum += clues[off + j]!;
  if (sum + k - 1 > n) return -1;

  let filled = 0;
  let unk = 0;
  for (let i = 0; i < n; i++) {
    const v = scratch[i]!;
    if (v === 1) filled++;
    else if (v === 0) unk++;
  }
  if (filled > sum || filled + unk < sum) return -1;
  if (unk === 0) {
    let j = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (scratch[i] === 1) run++;
      else if (run) {
        if (j >= k || clues[off + j] !== run) return -1;
        j++;
        run = 0;
      }
    }
    if (run) {
      if (j >= k || clues[off + j] !== run) return -1;
      j++;
    }
    if (j !== k) return -1;
    setKnownProbs(n);
    return 1;
  }

  const stride = k + 1;
  const cells = (n + 1) * stride;
  ways.fill(0, 0, cells);
  badPref[0] = 0;
  for (let i = 0; i < n; i++) badPref[i + 1] = badPref[i]! + (scratch[i] === -1 ? 1 : 0);
  ways[0] = 1;
  let capped = false;

  for (let i = 0; i <= n; i++) {
    const base = i * stride;
    for (let j = 0; j <= k; j++) {
      const w = ways[base + j]!;
      if (w === 0) continue;
      if (i < n && scratch[i] !== 1) {
        const idx = base + stride + j;
        const nw = ways[idx]! + w;
        if (nw >= WAYCAP) {
          ways[idx] = WAYCAP;
          capped = true;
        } else ways[idx] = nw;
      }
      if (j < k) {
        const L = clues[off + j]!;
        const end = i + L;
        if (end <= n && badPref[end]! - badPref[i]! === 0) {
          let idx = -1;
          if (end === n) {
            if (j + 1 === k) idx = n * stride + k;
          } else if (scratch[end] !== 1) idx = (end + 1) * stride + j + 1;
          if (idx >= 0) {
            const nw = ways[idx]! + w;
            if (nw >= WAYCAP) {
              ways[idx] = WAYCAP;
              capped = true;
            } else ways[idx] = nw;
          }
        }
      }
    }
  }

  const total = ways[n * stride + k]!;
  if (total === 0) return -1;
  if (total >= WAYCAP) capped = true;

  good.fill(0, 0, cells);
  good[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * stride;
    for (let j = 0; j <= k; j++) {
      if (ways[base + j] === 0) continue;
      let g = 0;
      if (scratch[i] !== 1 && good[base + stride + j] === 1) g = 1;
      if (g === 0 && j < k) {
        const L = clues[off + j]!;
        const end = i + L;
        if (end <= n && badPref[end]! - badPref[i]! === 0) {
          if (end === n) {
            if (j + 1 === k) g = 1;
          } else if (scratch[end] !== 1 && good[(end + 1) * stride + j + 1] === 1) g = 1;
        }
      }
      if (g) good[base + j] = 1;
    }
  }

  if (!capped) {
    bwd.fill(0, 0, cells);
    bwd[n * stride + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * stride;
      for (let j = 0; j <= k; j++) {
        if (good[base + j] === 0) continue;
        let s = 0;
        if (scratch[i] !== 1 && good[base + stride + j] === 1) s += bwd[base + stride + j]!;
        if (j < k) {
          const L = clues[off + j]!;
          const end = i + L;
          if (end <= n && badPref[end]! - badPref[i]! === 0) {
            if (end === n) {
              if (j + 1 === k) s += bwd[n * stride + k]!;
            } else if (scratch[end] !== 1 && good[(end + 1) * stride + j + 1] === 1) {
              s += bwd[(end + 1) * stride + j + 1]!;
            }
          }
        }
        bwd[base + j] = s;
      }
    }
    fdiff.fill(0, 0, n + 1);
    for (let i = 0; i <= n; i++) {
      const base = i * stride;
      for (let j = 0; j <= k; j++) {
        if (good[base + j] === 0 || j >= k) continue;
        const L = clues[off + j]!;
        const end = i + L;
        if (end > n || badPref[end]! - badPref[i]! !== 0) continue;
        let dest = -1;
        if (end === n) {
          if (j + 1 === k) dest = n * stride + k;
        } else if (scratch[end] !== 1 && good[(end + 1) * stride + j + 1] === 1) {
          dest = (end + 1) * stride + j + 1;
        }
        if (dest < 0) continue;
        const contrib = ways[base + j]! * bwd[dest]!;
        fdiff[i] = fdiff[i]! + contrib;
        fdiff[end] = fdiff[end]! - contrib;
      }
    }
    let acc = 0;
    for (let i = 0; i < n; i++) {
      acc += fdiff[i]!;
      const pr = acc / total;
      lastProb[i] = pr < 0 ? 0 : pr > 1 ? 1 : pr;
    }
  } else {
    for (let i = 0; i < n; i++) lastProb[i] = scratch[i] === 1 ? 1 : scratch[i] === -1 ? 0 : 0.5;
  }

  diff.fill(0, 0, n + 1);
  canE.fill(0, 0, n);
  for (let i = 0; i <= n; i++) {
    const base = i * stride;
    for (let j = 0; j <= k; j++) {
      if (good[base + j] === 0) continue;
      if (i < n && scratch[i] !== 1 && good[base + stride + j] === 1) canE[i] = 1;
      if (j < k) {
        const L = clues[off + j]!;
        const end = i + L;
        if (end <= n && badPref[end]! - badPref[i]! === 0) {
          let ok = false;
          if (end === n) ok = j + 1 === k;
          else ok = scratch[end] !== 1 && good[(end + 1) * stride + j + 1] === 1;
          if (ok) {
            diff[i]!++;
            diff[end]!--;
            if (end < n) canE[end] = 1;
          }
        }
      }
    }
  }

  let accB = 0;
  for (let i = 0; i < n; i++) {
    accB += diff[i]!;
    const f = accB > 0;
    const e = canE[i] === 1;
    const cur = scratch[i]!;
    if (cur === 1) {
      if (!f) return -1;
      lastProb[i] = 1;
    } else if (cur === -1) {
      if (!e) return -1;
      lastProb[i] = 0;
    } else if (f && !e) {
      scratch[i] = 1;
      lastProb[i] = 1;
    } else if (e && !f) {
      scratch[i] = -1;
      lastProb[i] = 0;
    } else if (!f && !e) return -1;
  }
  return total;
}

function solvePuzzle(width: number, height: number, rowClues: number[][], colClues: number[][]): Int8Array | null {
  const W = width;
  const H = height;
  const N = W * H;
  const lines = H + W;
  const grid = new Int8Array(N);
  const rowUnk = new Int16Array(H);
  const colUnk = new Int16Array(W);
  const rowFilled = new Int16Array(H);
  const colFilled = new Int16Array(W);
  const rowSum = new Int16Array(H);
  const colSum = new Int16Array(W);
  const rowProb = new Float64Array(N);
  const colProb = new Float64Array(N);
  rowProb.fill(0.5);
  colProb.fill(0.5);
  const lineWays = new Float64Array(lines);
  lineWays.fill(WAYCAP);

  let clueN = 0;
  for (const c of rowClues) clueN += c.length;
  for (const c of colClues) clueN += c.length;
  const clues = new Int16Array(Math.max(1, clueN));
  const rowOff = new Int32Array(H);
  const rowK = new Int16Array(H);
  const colOff = new Int32Array(W);
  const colK = new Int16Array(W);
  let cp = 0;
  for (let y = 0; y < H; y++) {
    rowOff[y] = cp;
    rowK[y] = rowClues[y]!.length;
    rowUnk[y] = W;
    let rs = 0;
    for (const v of rowClues[y]!) {
      clues[cp++] = v;
      rs += v;
    }
    rowSum[y] = rs;
  }
  for (let x = 0; x < W; x++) {
    colOff[x] = cp;
    colK[x] = colClues[x]!.length;
    colUnk[x] = H;
    let cs = 0;
    for (const v of colClues[x]!) {
      clues[cp++] = v;
      cs += v;
    }
    colSum[x] = cs;
  }

  const caches: Map<string, Hit | null>[] = new Array(lines);
  for (let i = 0; i < lines; i++) caches[i] = new Map();

  const stack = new Int32Array(N);
  let sp = 0;
  const qCap = lines + 1;
  const q = new Int32Array(qCap);
  const inQ = new Uint8Array(lines);
  const probDirty = new Uint8Array(lines);
  let qh = 0;
  let qt = 0;
  let applying = -1;
  let nodes = 0;
  let nodeLimit = 40_000;
  let ceiling = 1e15;
  let assignLevel = 0;
  let conflictAt = 0;
  let budgetHit = false;
  const cellLevel = new Int16Array(N);

  function enqueue(id: number): void {
    if (inQ[id]) return;
    inQ[id] = 1;
    q[qt] = id;
    qt++;
    if (qt === qCap) qt = 0;
  }
  function clearQueue(): void {
    while (qh !== qt) {
      inQ[q[qh]!] = 0;
      qh++;
      if (qh === qCap) qh = 0;
    }
  }
  function writeProbs(isRow: boolean, idx: number, n: number): void {
    if (isRow) {
      const b = idx * W;
      for (let i = 0; i < n; i++) rowProb[b + i] = lastProb[i]!;
    } else {
      for (let i = 0; i < n; i++) colProb[i * W + idx] = lastProb[i]!;
    }
  }
  function setCell(p: number, v: number): boolean {
    const cur = grid[p]!;
    if (cur === v) return true;
    if (cur !== 0) return false;
    grid[p] = v;
    cellLevel[p] = assignLevel;
    stack[sp++] = p;
    const y = (p / W) | 0;
    const x = p - y * W;
    rowUnk[y]!--;
    colUnk[x]!--;
    if (v === 1) {
      rowFilled[y]!++;
      colFilled[x]!++;
    }
    if (y !== applying) enqueue(y);
    const colId = H + x;
    if (colId !== applying) enqueue(colId);
    return true;
  }
  function undo(mark: number): void {
    while (sp > mark) {
      const p = stack[--sp]!;
      const v = grid[p]!;
      grid[p] = 0;
      const y = (p / W) | 0;
      const x = p - y * W;
      rowUnk[y]!++;
      colUnk[x]!++;
      if (v === 1) {
        rowFilled[y]!--;
        colFilled[x]!--;
      }
      probDirty[y] = 1;
      probDirty[H + x] = 1;
    }
  }

  function loadLine(id: number): { isRow: boolean; idx: number; n: number; off: number; k: number } {
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    const n = isRow ? W : H;
    const off = isRow ? rowOff[idx]! : colOff[idx]!;
    const k = isRow ? rowK[idx]! : colK[idx]!;
    if (isRow) {
      const b = idx * W;
      for (let i = 0; i < n; i++) scratch[i] = grid[b + i]!;
    } else {
      for (let i = 0; i < n; i++) scratch[i] = grid[i * W + idx]!;
    }
    return { isRow, idx, n, off, k };
  }

  function applyScratch(isRow: boolean, idx: number, n: number): boolean {
    applying = idApplying(isRow, idx);
    let ok = true;
    if (isRow) {
      const b = idx * W;
      for (let i = 0; i < n; i++) {
        const v = scratch[i]!;
        if (v !== grid[b + i] && !setCell(b + i, v)) {
          ok = false;
          break;
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        const p = i * W + idx;
        const v = scratch[i]!;
        if (v !== grid[p] && !setCell(p, v)) {
          ok = false;
          break;
        }
      }
    }
    applying = -1;
    return ok;
  }
  function idApplying(isRow: boolean, idx: number): number {
    return isRow ? idx : H + idx;
  }

  function lineMaxLevel(isRow: boolean, idx: number, n: number): number {
    let c = 0;
    if (isRow) {
      const b = idx * W;
      for (let i = 0; i < n; i++) {
        const p = b + i;
        if (grid[p] !== 0 && cellLevel[p]! > c) c = cellLevel[p]!;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const p = i * W + idx;
        if (grid[p] !== 0 && cellLevel[p]! > c) c = cellLevel[p]!;
      }
    }
    return c;
  }

  function solveLine(id: number): boolean {
    probDirty[id] = 0;
    const { isRow, idx, n, off, k } = loadLine(id);
    let filled = 0;
    let unk = 0;
    let sum = 0;
    for (let j = 0; j < k; j++) sum += clues[off + j]!;
    for (let i = 0; i < n; i++) {
      const v = scratch[i]!;
      if (v === 1) filled++;
      else if (v === 0) unk++;
    }
    const useCache = !(unk === 0 || filled > sum || filled + unk < sum || (k === 0 && filled > 0));
    let key = '';
    if (useCache) {
      for (let i = 0; i < n; i++) keyBuf[i] = scratch[i]! + 1;
      key = clueKey(n);
      const hit = caches[id]!.get(key);
      if (hit !== undefined) {
        if (hit === null) {
          conflictAt = lineMaxLevel(isRow, idx, n);
          return false;
        }
        for (let i = 0; i < n; i++) {
          scratch[i] = hit.d[i]!;
          lastProb[i] = hit.p[i]!;
        }
        lineWays[id] = hit.w;
        writeProbs(isRow, idx, n);
        const prev = assignLevel;
        assignLevel = lineMaxLevel(isRow, idx, n);
        const ok = applyScratch(isRow, idx, n);
        assignLevel = prev;
        if (!ok) conflictAt = lineMaxLevel(isRow, idx, n);
        return ok;
      }
    }
    const res = settle(n, clues, off, k);
    if (res < 0) {
      if (useCache) caches[id]!.set(key, null);
      conflictAt = lineMaxLevel(isRow, idx, n);
      return false;
    }
    if (useCache) {
      const d = new Int8Array(n);
      const p = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        d[i] = scratch[i]!;
        p[i] = lastProb[i]!;
      }
      caches[id]!.set(key, { d, w: res, p });
    }
    lineWays[id] = res;
    writeProbs(isRow, idx, n);
    const prev = assignLevel;
    assignLevel = lineMaxLevel(isRow, idx, n);
    const ok = applyScratch(isRow, idx, n);
    assignLevel = prev;
    if (!ok) conflictAt = lineMaxLevel(isRow, idx, n);
    return ok;
  }

  function propagate(): boolean {
    while (qh !== qt) {
      const id = q[qh]!;
      inQ[id] = 0;
      qh++;
      if (qh === qCap) qh = 0;
      if (!solveLine(id)) {
        clearQueue();
        return false;
      }
    }
    return true;
  }

  function refreshProbs(): boolean {
    for (let id = 0; id < lines; id++) {
      if (probDirty[id]) enqueue(id);
    }
    return propagate();
  }

  function logit(p: number): number {
    const x = p < 1e-4 ? 1e-4 : p > 1 - 1e-4 ? 1 - 1e-4 : p;
    return Math.log(x / (1 - x));
  }

  /** Global pick: tightest lines, cell with the strongest row/column agreement. */
  function pickCombined(): { p: number; v: number; mag: number } {
    let p = -1;
    let v = 1;
    let best = -1;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== 0) continue;
      const y = (i / W) | 0;
      const x = i - y * W;
      const lo = logit(rowProb[i]!) + logit(colProb[i]!);
      const mag = lo < 0 ? -lo : lo;
      const rw = lineWays[y]!;
      const cw = lineWays[H + x]!;
      const tw = rw < cw ? rw : cw;
      const score = mag * 1000 + 8000 / Math.log(tw + 2);
      if (score > best || (score === best && (p < 0 || i < p))) {
        best = score;
        p = i;
        v = lo >= 0 ? 1 : -1;
      }
    }
    return { p, v, mag: best };
  }

  function tightestLine(): number {
    let best = -1;
    let bestW = Infinity;
    let bestUnk = 1e9;
    for (let id = 0; id < lines; id++) {
      const unk = id < H ? rowUnk[id]! : colUnk[id - H]!;
      if (unk === 0) continue;
      const w = lineWays[id]!;
      if (w < bestW || (w === bestW && unk < bestUnk)) {
        bestW = w;
        bestUnk = unk;
        best = id;
      }
    }
    return best;
  }

  function listPatterns(n: number, off: number, k: number, limit: number): Int8Array[] | null {
    const stride = k + 1;
    const total = ways[n * stride + k]!;
    if (!(total >= 1) || total > limit) return null;
    const pat = new Int8Array(n);
    const out: Int8Array[] = [];
    const rec = (i: number, j: number): boolean => {
      if (out.length > limit) return false;
      if (i === n) {
        if (j === k) {
          const c = new Int8Array(n);
          for (let t = 0; t < n; t++) c[t] = pat[t]!;
          out.push(c);
        }
        return out.length <= limit;
      }
      if (good[i * stride + j] !== 1) return true;
      if (scratch[i] !== 1 && i + 1 <= n && good[(i + 1) * stride + j] === 1) {
        pat[i] = -1;
        if (!rec(i + 1, j)) return false;
      }
      if (j < k) {
        const L = clues[off + j]!;
        const end = i + L;
        if (end <= n) {
          let blocked = false;
          for (let t = i; t < end; t++) if (scratch[t] === -1) blocked = true;
          if (!blocked) {
            let ni = -1;
            if (end === n) {
              if (j + 1 === k && good[n * stride + k] === 1) ni = n;
            } else if (scratch[end] !== 1 && good[(end + 1) * stride + j + 1] === 1) ni = end + 1;
            if (ni >= 0) {
              for (let t = i; t < end; t++) pat[t] = 1;
              if (end < n) pat[end] = -1;
              if (!rec(ni, j + 1)) return false;
            }
          }
        }
      }
      return true;
    };
    if (!rec(0, 0) || out.length === 0 || out.length > limit) return null;
    return out;
  }

  function applyPat(isRow: boolean, idx: number, pat: Int8Array, n: number): boolean {
    if (isRow) {
      const b = idx * W;
      for (let i = 0; i < n; i++) {
        const v = pat[i]!;
        if (grid[b + i] !== v && !setCell(b + i, v)) return false;
      }
    } else {
      for (let i = 0; i < n; i++) {
        const pos = i * W + idx;
        const v = pat[i]!;
        if (grid[pos] !== v && !setCell(pos, v)) return false;
      }
    }
    return true;
  }

  function pickOld(): { p: number; v: number } {
    let bestLine = -1;
    let bestW = Infinity;
    let bestUnk = 1e9;
    for (let id = 0; id < lines; id++) {
      const unk = id < H ? rowUnk[id]! : colUnk[id - H]!;
      if (unk === 0) continue;
      const w = lineWays[id]!;
      if (w < bestW || (w === bestW && unk < bestUnk)) {
        bestW = w;
        bestUnk = unk;
        bestLine = id;
      }
    }
    if (bestLine < 0) return { p: -1, v: 1 };
    let p = -1;
    let crossU = 1e9;
    if (bestLine < H) {
      const y = bestLine;
      const b = y * W;
      for (let x = 0; x < W; x++) {
        if (grid[b + x] !== 0) continue;
        const u = colUnk[x]!;
        if (u < crossU) {
          crossU = u;
          p = b + x;
        }
      }
    } else {
      const x = bestLine - H;
      for (let y = 0; y < H; y++) {
        const pos = y * W + x;
        if (grid[pos] !== 0) continue;
        const u = rowUnk[y]!;
        if (u < crossU) {
          crossU = u;
          p = pos;
        }
      }
    }
    if (p < 0) return { p: -1, v: 1 };
    const y = (p / W) | 0;
    const x = p - y * W;
    const ru = rowUnk[y]!;
    const cu = colUnk[x]!;
    const rn = rowSum[y]! - rowFilled[y]!;
    const cn = colSum[x]! - colFilled[x]!;
    const fill = rn * cu + cn * ru >= ru * cu;
    return { p, v: fill ? 1 : -1 };
  }

  function searchOld(depth: number): boolean {
    if (nodes++ > 40_000) return false;
    const mark = sp;
    if (!propagate()) {
      undo(mark);
      return false;
    }
    const b = pickOld();
    if (b.p < 0) return true;
    for (let t = 0; t < 2; t++) {
      const v = t === 0 ? b.v : -b.v;
      const base = sp;
      if (setCell(b.p, v) && searchOld(depth + 1)) return true;
      undo(base);
    }
    undo(mark);
    return false;
  }

  let shallowLeft = 0;

  function shallowProbe(rounds: number): boolean {
    const topP = new Int32Array(8);
    const topS = new Float64Array(8);
    for (let round = 0; round < rounds && shallowLeft > 0; round++) {
      let ntop = 0;
      for (let i = 0; i < N; i++) {
        if (grid[i] !== 0) continue;
        const y = (i / W) | 0;
        const x = i - y * W;
        const lo = logit(rowProb[i]!) + logit(colProb[i]!);
        const mag = lo < 0 ? -lo : lo;
        const rw = lineWays[y]!;
        const cw = lineWays[H + x]!;
        const tw = rw < cw ? rw : cw;
        const score = mag * 1000 + 8000 / Math.log(tw + 2);
        if (ntop < 8) {
          topP[ntop] = i;
          topS[ntop] = score;
          ntop++;
        } else {
          let worst = 0;
          for (let t = 1; t < 8; t++) if (topS[t]! < topS[worst]!) worst = t;
          if (score > topS[worst]!) {
            topS[worst] = score;
            topP[worst] = i;
          }
        }
      }
      if (ntop === 0) return true;
      let forced = false;
      for (let t = 0; t < ntop && shallowLeft > 0; t++) {
        const i = topP[t]!;
        if (grid[i] !== 0) continue;
        shallowLeft--;
        const r = probeOne(i);
        if (r < 0) return false;
        if (r > 0) {
          forced = true;
          break;
        }
      }
      if (!forced) return true;
      if (!propagate() || !refreshProbs()) return false;
    }
    return true;
  }

  function branchPatterns(lineId: number, depth: number): boolean | null {
    const info = loadLine(lineId);
    const res = settle(info.n, clues, info.off, info.k);
    if (res < 0) {
      conflictAt = lineMaxLevel(info.isRow, info.idx, info.n);
      return false;
    }
    if (res > 60) return null;
    const pats = listPatterns(info.n, info.off, info.k, 60);
    if (!pats) return null;
    const scores = new Float64Array(pats.length);
    for (let pi = 0; pi < pats.length; pi++) {
      const pat = pats[pi]!;
      let s = 0;
      for (let i = 0; i < info.n; i++) {
        const cross = info.isRow ? colProb[info.idx * W + i]! : rowProb[i * W + info.idx]!;
        const pr = pat[i] === 1 ? cross : 1 - cross;
        s += Math.round((pr < 0 ? 0 : pr > 1 ? 1 : pr) * 1000);
      }
      scores[pi] = s;
    }
    const ord = new Int32Array(pats.length);
    for (let i = 0; i < pats.length; i++) ord[i] = i;
    ord.sort((a, b) => {
      const d = scores[b]! - scores[a]!;
      if (d !== 0) return d < 0 ? -1 : 1;
      const pa = pats[a]!;
      const pb = pats[b]!;
      for (let i = 0; i < info.n; i++) {
        if (pa[i] !== pb[i]) return (pb[i]! - pa[i]!) || 0;
      }
      return a - b;
    });
    const npat = ord.length;
    const dead = new Uint8Array(npat);
    const slices = depth < 5 ? [500, 2500] : [1e15];
    let relevant = false;
    for (let s = 0; s < slices.length; s++) {
      const slice = slices[s]!;
      for (let t = 0; t < npat; t++) {
        if (dead[t] || budgetHit) continue;
        if (nodes > nodeLimit) {
          budgetHit = true;
          break;
        }
        const pat = pats[ord[t]!]!;
        assignLevel = depth + 1;
        const base = sp;
        const before = nodes;
        const saved = ceiling;
        const cap = nodes + slice;
        ceiling = cap < saved ? cap : saved;
        const ok = applyPat(info.isRow, info.idx, pat, info.n) && search(depth + 1);
        ceiling = saved;
        undo(base);
        if (ok) return true;
        if (budgetHit) return false;
        if (conflictAt < depth + 1) return false;
        relevant = true;
        if (nodes - before < slice) dead[t] = 1;
      }
    }
    if (relevant) conflictAt = depth;
    return false;
  }

  function search(depth: number): boolean {
    if (budgetHit) return false;
    if (nodes > ceiling) return false;
    if (nodes++ > nodeLimit) {
      budgetHit = true;
      return false;
    }
    const mark = sp;
    assignLevel = depth;
    if (!propagate() || !refreshProbs()) {
      undo(mark);
      return false;
    }
    if (depth <= 2 && shallowLeft > 0) {
      if (!shallowProbe(2)) {
        undo(mark);
        if (!budgetHit && conflictAt > depth) conflictAt = depth;
        return false;
      }
    }
    const line = tightestLine();
    if (line >= 0 && lineWays[line]! <= 60 && lineWays[line]! >= 1) {
      const branched = branchPatterns(line, depth);
      if (branched !== null) {
        if (!branched) undo(mark);
        return branched;
      }
    }
    const b = pickCombined();
    if (b.p < 0) return true;
    let relevant = false;
    for (let t = 0; t < 2; t++) {
      if (budgetHit) break;
      const v = t === 0 ? b.v : -b.v;
      assignLevel = depth + 1;
      const base = sp;
      const ok = setCell(b.p, v) && search(depth + 1);
      undo(base);
      if (ok) return true;
      if (budgetHit) break;
      if (conflictAt < depth + 1) {
        undo(mark);
        return false;
      }
      relevant = true;
    }
    if (relevant && !budgetHit && conflictAt >= depth + 1) conflictAt = depth;
    undo(mark);
    return false;
  }

  let probes = 0;
  let gen = 1;
  const cand = new Int32Array(N);
  const order = new Int32Array(N);
  const snapA = new Int32Array(N);
  const snapAv = new Int8Array(N);
  const snapB = new Int32Array(N);
  const snapBv = new Int8Array(N);
  const stamp = new Int32Array(N);
  const stampV = new Int8Array(N);
  function probeOne(i: number): number {
    const base = sp;
    const ok1 = setCell(i, 1) && propagate();
    let n1 = 0;
    if (ok1) {
      n1 = sp - base;
      for (let k = 0; k < n1; k++) {
        const p = stack[base + k]!;
        snapA[k] = p;
        snapAv[k] = grid[p]!;
      }
    }
    undo(base);
    const ok0 = setCell(i, -1) && propagate();
    let n0 = 0;
    if (ok0) {
      n0 = sp - base;
      for (let k = 0; k < n0; k++) {
        const p = stack[base + k]!;
        snapB[k] = p;
        snapBv[k] = grid[p]!;
      }
    }
    undo(base);
    if (!ok1 && !ok0) return -1;
    if (!ok1) return setCell(i, -1) ? 1 : -1;
    if (!ok0) return setCell(i, 1) ? 1 : -1;
    gen++;
    if (gen === 0x7fffffff) {
      stamp.fill(0);
      gen = 1;
    }
    for (let k = 0; k < n1; k++) {
      const p = snapA[k]!;
      if (p === i) continue;
      stamp[p] = gen;
      stampV[p] = snapAv[k]!;
    }
    let any = false;
    for (let k = 0; k < n0; k++) {
      const p = snapB[k]!;
      if (p === i) continue;
      if (stamp[p] === gen && stampV[p] === snapBv[k] && grid[p] === 0) {
        if (!setCell(p, snapBv[k]!)) return -1;
        any = true;
      }
    }
    return any ? 1 : 0;
  }
  function tight(i: number): number {
    const y = (i / W) | 0;
    const x = i - y * W;
    const a = lineWays[y]!;
    const b = lineWays[H + x]!;
    return a < b ? a : b;
  }
  function probePass(cap: number): boolean {
    while (probes < cap) {
      if (!propagate()) return false;
      let m = 0;
      for (let i = 0; i < N; i++) if (grid[i] === 0) cand[m++] = i;
      if (m === 0) return true;
      for (let i = 0; i < m; i++) order[i] = i;
      order.subarray(0, m).sort((ia, ib) => {
        const a = cand[ia]!;
        const b = cand[ib]!;
        const sa = tight(a);
        const sb = tight(b);
        return sa < sb ? -1 : sa > sb ? 1 : a - b;
      });
      let forced = false;
      for (let t = 0; t < m && probes < cap; t++) {
        const i = cand[order[t]!]!;
        if (grid[i] !== 0) continue;
        probes++;
        const r = probeOne(i);
        if (r < 0) return false;
        if (r > 0) {
          if (!propagate()) return false;
          forced = true;
          break;
        }
      }
      if (!forced) return true;
    }
    return propagate();
  }

  for (let id = 0; id < lines; id++) enqueue(id);
  if (!probePass(8000)) return null;
  let unkLeft = 0;
  for (let i = 0; i < N; i++) if (grid[i] === 0) unkLeft++;
  lineWays.fill(WAYCAP);
  for (let id = 0; id < lines; id++) enqueue(id);
  function greedyLds(root: number, attempts: number): boolean {
    const decided: number[] = [];
    const margin: number[] = [];
    const replay = (flipA: number, flipB: number): boolean => {
      undo(root);
      clearQueue();
      assignLevel = 0;
      if (!propagate() || !refreshProbs()) return false;
      let step = 0;
      while (step <= N) {
        let forced = true;
        while (forced) {
          forced = false;
          const b = pickCombined();
          if (b.p < 0) return true;
          const lo = logit(rowProb[b.p]!) + logit(colProb[b.p]!);
          const mag = lo < 0 ? -lo : lo;
          if (mag < 1.2) break;
          const base = sp;
          const bad = !(setCell(b.p, -b.v) && propagate());
          undo(base);
          clearQueue();
          if (!refreshProbs()) return false;
          if (!bad) break;
          if (!(setCell(b.p, b.v) && propagate() && refreshProbs())) return false;
          forced = true;
        }
        const b = pickCombined();
        if (b.p < 0) return true;
        let v = b.v;
        if (step === flipA || step === flipB) v = -b.v;
        if (flipA < 0) {
          decided.push(b.p);
          const lo = logit(rowProb[b.p]!) + logit(colProb[b.p]!);
          margin.push(lo < 0 ? -lo : lo);
        }
        assignLevel = 1;
        if (!setCell(b.p, v) || !propagate()) return false;
        step++;
      }
      return false;
    };
    if (replay(-1, -2)) return true;
    const ord: number[] = [];
    for (let i = 0; i < decided.length; i++) ord.push(i);
    ord.sort((a, b) => (margin[a]! < margin[b]! ? -1 : margin[a]! > margin[b]! ? 1 : a - b));
    const limit = attempts < ord.length ? attempts : ord.length;
    for (let t = 0; t < limit; t++) {
      if (replay(ord[t]!, -2)) return true;
    }
    // Two flips among the least confident decisions.
    undo(root);
    return false;
  }

  const skipOld = unkLeft > 1500;
  if (skipOld) {
    const root = sp;
    if (!greedyLds(root, 0)) {
      undo(root);
      clearQueue();
      nodeLimit = 50_000;
      shallowLeft = 600;
      nodes = 0;
      budgetHit = false;
      if (!propagate() || !search(0)) return null;
    }
  } else if (!searchOld(0)) {
    undo(0);
    clearQueue();
    lineWays.fill(WAYCAP);
    nodes = 0;
    for (let id = 0; id < lines; id++) enqueue(id);
    if (!search(0)) return null;
  }
  for (let i = 0; i < N; i++) if (grid[i] === 0) return null;
  return grid;
}

function parseClue(s: string): number[] {
  const t = s.trim();
  if (t === '' || t === '0') return [];
  return t.split(' ').map((x) => Number(x));
}

function same(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function runsOf(grid: Int8Array, w: number, h: number, y: number, x: number, col: boolean): number[] {
  const out: number[] = [];
  let run = 0;
  const n = col ? h : w;
  for (let i = 0; i < n; i++) {
    const filled = col ? grid[i * w + x] === 1 : grid[y * w + i] === 1;
    if (filled) run++;
    else if (run) {
      out.push(run);
      run = 0;
    }
  }
  if (run) out.push(run);
  return out;
}

function verify(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][]): boolean {
  for (let y = 0; y < h; y++) if (!same(runsOf(grid, w, h, y, 0, false), rows[y]!)) return false;
  for (let x = 0; x < w; x++) if (!same(runsOf(grid, w, h, 0, x, true), cols[x]!)) return false;
  return true;
}

function render(grid: Int8Array, w: number, h: number): string {
  let s = '';
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) s += grid[y * w + x] === 1 ? '#' : '.';
    s += '\n';
  }
  return s;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8').trim();
    const lines = text.split('\n');
    const wh = lines[0]!.split(' ');
    const width = Number(wh[0]);
    const height = Number(wh[1]);
    const rows: number[][] = [];
    const cols: number[][] = [];
    for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y]!));
    for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x]!));
    const solved = solvePuzzle(width, height, rows, cols);
    const body =
      solved && verify(solved, width, height, rows, cols)
        ? render(solved, width, height)
        : ('.'.repeat(width) + '\n').repeat(height);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), body);
  }
}

main();
