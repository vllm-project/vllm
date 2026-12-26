// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// One independent CTA per pair of SM90 ranks. Each scans the same 129
// offsets, then writes only its own lists. No queue, atomics or grid sync.
constexpr int E = 128, TEAMS = 66, CAP = 224, WAVES = 4;
struct List {
  int start, size, pad0, pad1;
};
struct __align__(16) Tile {
  int row, wc, col, valid, mc, first, last, visit;
};
static_assert(sizeof(List) == 16 && sizeof(Tile) == 32, "live list ABI");
#define D __device__ __forceinline__
D void require(bool ok) {
  if (!ok) __trap();
}

struct Prefix {
  int turns, cost, bands;
  D Prefix operator+(Prefix b) const {
    return {turns + b.turns, cost + b.cost, bands + b.bands};
  }
};
struct Scratch {
  int row[E + 1];
  Prefix p[E + 1], warp[4];
  int cut[2 * WAVES], band[2 * WAVES], partial[2 * WAVES];
};

// MM2: 384-row W multicast, plus the balanced tail substitutions.
// 7 -> 4+3, 8 -> 6+2, 5 -> 3+2 (units of 64). MM1 has 256-row
// multicast and splits a 3-unit tail into 2+1 private-W bands.
struct Groups {
  int full, a, b;
};
D Groups groups(int rows, bool down) {
  int u = (rows + 63) / 64;
  if (!down) return {u / 4, u % 4 == 3 ? 2 : u % 4, int(u % 4 == 3)};
  int q = u / 6, r = u % 6;
  if (q && r == 1) return {q - 1, 4, 3};
  if (r == 5) return {q, 3, 2};
  return {q, r, 0};
}
D int turns(int u, bool down) {
  return !u ? 0 : (u >= 4 ? 2 : 1) * (down ? 11 : 4);
}
// Rounded steady-state tile costs, in ~400-cycle units, not a prediction.
D int price(int u) { return u == 6 || u == 3 ? 14 : u == 1 ? 10 : 12; }
D Prefix work(Groups g, bool down) {
  int f = g.full * turns(down ? 6 : 4, down), a = turns(g.a, down),
      b = turns(g.b, down);
  return {f + a + b, 14 * f + price(g.a) * a + price(g.b) * b,
          g.full + (g.a != 0) + (g.b != 0)};
}
template <bool Weighted>
D int find_expert(const Scratch& s, int pos) {
  int e = 0;
#pragma unroll
  for (int bit = 64; bit; bit >>= 1) {
    Prefix p = s.p[e + bit];
    if ((Weighted ? p.cost : p.turns) <= pos) e += bit;
  }
  return e;
}
struct Band {
  int row, units, index, first, cost;
};
template <bool Weighted>
D Band locate(const Scratch& s, int e, int pos, bool down) {
  Prefix p = s.p[e];
  Groups g = groups(s.row[e + 1] - s.row[e], down);
  int u = down ? 6 : 4, width = turns(u, down);
  int d = pos - (Weighted ? p.cost : p.turns);
  int i = d / (Weighted ? 14 * width : width);
  if (i > g.full) i = g.full;
  int row = s.row[e] + i * u * 64;
  int start = p.turns + i * width, cost = p.cost + i * width * 14;
  if (i == g.full) {
    u = g.a;
    int n = turns(u, down);
    if (pos >= (Weighted ? cost + n * price(u) : start + n)) {
      row += u * 64;
      start += n;
      cost += n * price(u);
      ++i;
      u = g.b;
    }
  }
  return {row, u, p.bands + i, start, cost};
}

// Consecutive weighted intervals within a wave share the very same cut.
// Snap singleton fragments to the band edge: BOTH alternating consumers
// must see a final turn. Adjacent cuts in a short workload can coincide.
D void boundary(Scratch& s, int t, int team, int waves) {
  int i = (t / 2) * TEAMS + team + (t & 1), den = waves * TEAMS;
  Prefix end = s.p[E];
  int pos = (end.cost * i + den / 2) / den;
  int at = end.turns, band = end.bands, partial = 0;
  if (pos < end.cost) {
    int e = find_expert<true>(s, pos);
    Band b = locate<true>(s, e, pos, true);
    int per = price(b.units), n = turns(b.units, true);
    int k = (pos - b.cost + per / 2) / per;
    // For very sparse/padded calls several cuts may fall in one
    // band. Use only even interior boundaries, plus the band end.
    if (end.cost < 4 * 14 * den) k = (k + 1) & ~1;
    if (k <= 1) k = 0;
    if (k >= n - 1) k = n;
    at = b.first + k;
    band = b.index + (k == n);
    partial = k > 0 && k < n;
  }
  s.cut[t] = at;
  s.band[t] = band;
  s.partial[t] = partial;
}

D void emit(const Scratch& s, List* lists, Tile* tiles, int team, int t,
            bool down, int waves) {
  int total = s.p[E].turns;
  int size = (total + TEAMS - 1 - team) / TEAMS;
  int pos = t * TEAMS + team, lo = 0, hi = 0, visit_base = 0;
  if (down) {
    size = 0;
    int visits = 0;
#pragma unroll
    for (int j = 0; j < 2 * WAVES; j += 2) {
      if (j >= 2 * waves) break;
      int a = s.cut[j], z = s.cut[j + 1], next = size + z - a;
      if (t >= size && t < next) {
        pos = a + t - size;
        lo = a;
        hi = z;
        visit_base = visits - s.band[j];
      }
      if (z > a) {
        // Count intersected bands, including a split final band.
        visits += s.band[j + 1] - s.band[j] + s.partial[j + 1];
      }
      size = next;
    }
  }
  // MM1 <= 2*(rows/64+2*E) turns globally. MM2 <= 11*(rows/192+E);
  // price ratio <= 1.4 and each snapped cut moves <= 1.5*14+0.5
  // cost units. Even four waves at 131072 rows fit in 224 turns.
  require(size >= 0 && size <= (down ? CAP : 112));
  if (!t) {
    lists[2 * team] = {(2 * team) * CAP, size, 0, 0};
    lists[2 * team + 1] = {(2 * team + 1) * CAP, size, 0, 0};
  }
  if (t >= size) return;
  int e = find_expert<false>(s, pos);
  Band b = locate<false>(s, e, pos, down);
  int k = pos - b.first, n = turns(b.units, down);
  bool share = b.units >= 4;
  int m = b.units * (share ? 32 : 64);
  int first = down && (!k || pos == lo);
  int last = down && (k + 2 >= n || pos + 2 >= hi);
  int visit = down ? visit_base + b.index : 0;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    int row = b.row + (share ? r * m : 0);
    int v = s.row[e + 1] - row;
    int col = (share ? k : 2 * k + r) * (down ? 128 : 176);
    tiles[(2 * team + r) * CAP + t] = {row,
                                       e * (down ? 2816 : 1408) + col,
                                       col,
                                       v < m ? v : m,
                                       share  ? 2
                                       : down ? 0
                                              : 1,
                                       first,
                                       last,
                                       visit};
  }
}

extern "C" __global__ void plan(const void* offsets, List* lists, Tile* tiles,
                                int wide, int rows, int down) {
  __shared__ Scratch s;
  int t = threadIdx.x, lane = t % 32, warp = t / 32, team = blockIdx.x;
  auto read = [&](int i) -> long long {
    return wide ? ((const long long*)offsets)[i] : ((const int*)offsets)[i];
  };
  long long a = read(t), b = read(t + 1);
  require((t || !a) && a >= 0 && a <= b && b <= rows && rows <= 131072);
  s.row[t] = int(a);
  if (t == E - 1) s.row[E] = int(b);
  Prefix p = work(groups(int(b - a), down), down);
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    Prefix q = {__shfl_up_sync(~0u, p.turns, d), __shfl_up_sync(~0u, p.cost, d),
                __shfl_up_sync(~0u, p.bands, d)};
    if (lane >= d) p = p + q;
  }
  if (lane == 31) s.warp[warp] = p;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 3; ++j)
    if (warp > j) p = p + s.warp[j];
  if (!t) s.p[0] = {};
  s.p[t + 1] = p;
  __syncthreads();
  int waves =
      1 + (s.p[E].turns > 2200) + (s.p[E].turns > 4400) + (s.p[E].turns > 6600);
  if (down && t < 2 * waves) boundary(s, t, team, waves);
  __syncthreads();
  emit(s, lists, tiles, team, t, down, waves);
  if (down && t < CAP - E) emit(s, lists, tiles, team, t + E, true, waves);
}
