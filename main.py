#!/usr/bin/env python3
"""Chromatic Blitz: exact chromatic number for a batch of small graphs.

Reads the batch from /input/<id>.in and writes answers to /output/<id>.out
(locally: `python3 main.py in out`, or stdin -> stdout when /input is absent).

Method, per graph (n <= 32, adjacency as bit masks):
  * identical graphs in a batch are solved once (exact adjacency cache);
  * split into connected components (answer = max) and complement
    components / join parts (answer = sum), recursively; a degree proof
    (min degree > (n-2)/2, resp. max degree < n/2) skips the component
    scan when the graph is provably (complement-)connected, and children
    of a split inherit what is already known;
  * per leaf, vertex degrees are computed once and shared by the clique
    lower bound, the RLF upper bound and the exact search;
  * lower bound from greedy clique expansion (top-2 degree starts),
    upper bound from RLF greedy (forbidden-count selection, first colour
    class seeded by the highest-degree vertex);
  * exact k-colourability by DSATUR branch and bound with bitplane
    saturation masks (only newly saturated neighbours are touched),
    singleton propagation, forward checking, unused-colour symmetry
    breaking, a precoloured greedy clique, and degeneracy peeling of
    vertices whose degree is below k.  k runs from UB-1 down to LB; the
    first unsatisfiable k proves the chromatic number is k+1.
  * input is parsed line-wise with a precomputed edge-line table, with a
    token-stream fallback for any other whitespace layout.
"""

import gc
import os
import sys

sys.setrecursionlimit(10000)
_S = [str(i).encode() for i in range(32)]
_EDGE = {_S[u] + b" " + _S[v]: (u, 1 << v, v, 1 << u) for u in range(32) for v in range(32)}
_BIT = [1 << i for i in range(64)]


# ---------------------------------------------------------------- bounds


def rlf(adj, verts, vm, first_seed=-1):
    """Recursive Largest First, mask based, forbidden-count selection."""
    remaining = vm
    colours = 0
    while remaining:
        colours += 1
        if first_seed >= 0:
            seed, first_seed = first_seed, -1
        else:
            seed, bdeg = -1, -1
            m = remaining
            while m:
                b = m & -m
                m ^= b
                v = b.bit_length() - 1
                d = (adj[v] & remaining).bit_count()
                if d > bdeg:
                    seed, bdeg = v, d
        cls = 1 << seed
        cand = remaining & ~adj[seed] & ~cls
        forb = remaining & adj[seed]
        while cand:
            u, bf = -1, -1
            m = cand
            while m:
                b = m & -m
                m ^= b
                x = b.bit_length() - 1
                f = (adj[x] & forb).bit_count()
                if f > bf:
                    u, bf = x, f
            cls |= 1 << u
            cand &= ~adj[u] & ~(1 << u)
            forb |= adj[u] & remaining
        remaining &= ~cls
    return colours


def greedy_clique(adj, vm, order):
    best = []
    for s in order[:2]:
        clique = [s]
        cand = adj[s] & vm
        while cand:
            v, vdeg = -1, -1
            m = cand
            while m:
                b = m & -m
                m ^= b
                x = b.bit_length() - 1
                d = (adj[x] & cand).bit_count()
                if d > vdeg:
                    v, vdeg = x, d
            clique.append(v)
            cand &= adj[v]
        if len(clique) > len(best):
            best = clique
    return best


# -------------------------------------------------------------- k-colouring


def k_colourable(adj, verts, vm, k, clique, deg0):
    """True iff induced subgraph on verts (mask vm) is k-colourable.

    Bitplane saturation: plane[c] = mask of uncoloured vertices adjacent
    to colour c; assigning v colour c only iterates newly saturated
    neighbours.  No restricted neighbour lists are built.
    """
    deg = deg0[:]
    alive = vm
    queue = [v for v in verts if deg[v] < k]
    qi = 0
    while qi < len(queue):
        v = queue[qi]
        qi += 1
        bit_v = 1 << v
        if not alive & bit_v:
            continue
        alive ^= bit_v
        m = adj[v] & alive
        while m:
            b = m & -m
            m ^= b
            u = b.bit_length() - 1
            deg[u] -= 1
            if deg[u] == k - 1:
                queue.append(u)
    if not alive:
        return True
    if alive != vm:
        comps = components(adj, alive)
        if len(comps) > 1:
            for c in comps:
                cm = _mask(c)
                sub_deg = [0] * len(adj)
                for v in c:
                    sub_deg[v] = (adj[v] & cm).bit_count()
                if not k_colourable(adj, c, cm, k, (), sub_deg):
                    return False
            return True
        verts = []
        m = alive
        while m:
            b = m & -m
            m ^= b
            verts.append(b.bit_length() - 1)
        vm = alive
    colour = [-1] * len(adj)
    sat = [0] * len(adj)
    sat_cnt = [0] * len(adj)
    plane = [0] * k
    used_mask = 0
    pre = [v for v in clique if (vm >> v) & 1]
    uncol_mask = vm
    for c, v in enumerate(pre):
        colour[v] = c
        used_mask |= 1 << c
        uncol_mask ^= 1 << v
    for v in pre:
        c = colour[v]
        newly = adj[v] & uncol_mask & ~plane[c]
        plane[c] |= newly
        m = newly
        while m:
            b = m & -m
            m ^= b
            u = b.bit_length() - 1
            sat[u] |= 1 << c
            sat_cnt[u] += 1
            if sat_cnt[u] >= k:
                return False
    full = (1 << k) - 1
    uncoloured = [x for x in verts if colour[x] < 0]
    pos = [-1] * len(adj)
    for i, x in enumerate(uncoloured):
        pos[x] = i

    def search(left, used_mask, uncol_mask, fq, colour=colour, sat=sat, sat_cnt=sat_cnt, plane=plane, uncoloured=uncoloured, pos=pos, adj=adj, deg=deg, full=full, k=k):
        prop_assigned = []   # vertices coloured by propagation
        prop_newly = []      # (colour, processed newly mask) to undo
        conflict = False
        km1 = k - 1
        for v in fq:
            if conflict:
                break
            if colour[v] >= 0 or sat_cnt[v] != km1:
                continue
            b = full & ~sat[v]
            c = b.bit_length() - 1
            colour[v] = c
            used_mask |= b
            uncol_mask ^= 1 << v
            i = pos[v]
            last = uncoloured[-1]
            uncoloured[i] = last
            pos[last] = i
            uncoloured.pop()
            pos[v] = -1
            prop_assigned.append(v)
            left -= 1
            newly = adj[v] & uncol_mask & ~plane[c]
            if newly:
                plane[c] |= newly
                m = newly
                while m:
                    bb = m & -m
                    m ^= bb
                    u = bb.bit_length() - 1
                    sat[u] |= b
                    sc = sat_cnt[u] + 1
                    sat_cnt[u] = sc
                    if sc >= k:
                        conflict = True
                        break
                    if sc == km1:
                        fq.append(u)
                prop_newly.append((c, newly, newly ^ m))
        if not conflict and left == 0:
            return True
        if not conflict:
            v, bsc, bdeg, bi = -1, -1, -1, -1
            i = 0
            for x in uncoloured:
                sc = sat_cnt[x]
                if sc > bsc or (sc == bsc and deg[x] > bdeg):
                    v, bsc, bdeg, bi = x, sc, deg[x], i
                i += 1
            uncoloured[bi] = uncoloured[-1]
            pos[uncoloured[bi]] = bi
            uncoloured.pop()
            pos[v] = -1
            avail = full & ~sat[v]
            fresh = avail & ~used_mask
            if fresh:
                avail &= ~fresh | (fresh & -fresh)
            uncol_mask ^= 1 << v
            while avail:
                b = avail & -avail
                avail ^= b
                c = b.bit_length() - 1
                colour[v] = c
                newly = adj[v] & uncol_mask & ~plane[c]
                plane[c] |= newly
                child_fq = []
                ok = True
                m = newly
                while m:
                    bb = m & -m
                    m ^= bb
                    u = bb.bit_length() - 1
                    sat[u] |= b
                    sc = sat_cnt[u] + 1
                    sat_cnt[u] = sc
                    if sc >= k:
                        ok = False
                        break
                    if sc == km1:
                        child_fq.append(u)
                if ok and search(left - 1, used_mask | b, uncol_mask, child_fq):
                    return True
                plane[c] ^= newly
                m = newly ^ m
                while m:
                    bb = m & -m
                    m ^= bb
                    u = bb.bit_length() - 1
                    sat[u] ^= b
                    sat_cnt[u] -= 1
                colour[v] = -1
            uncol_mask |= 1 << v
            pos[v] = len(uncoloured)
            uncoloured.append(v)
        for c, newly, done in prop_newly:
            plane[c] ^= newly
            b = 1 << c
            m = done
            while m:
                bb = m & -m
                m ^= bb
                u = bb.bit_length() - 1
                sat[u] ^= b
                sat_cnt[u] -= 1
        for x in prop_assigned:
            colour[x] = -1
            pos[x] = len(uncoloured)
            uncoloured.append(x)
        return False

    init_fq = [x for x in uncoloured if sat_cnt[x] == k - 1]
    return search(len(verts) - len(pre), used_mask, uncol_mask, init_fq)

# -------------------------------------------------------------- components

def _mask(verts):
    m = 0
    for v in verts:
        m |= 1 << v
    return m


def components(adj, vm):
    unseen = vm
    comps = []
    while unseen:
        b = unseen & -unseen
        unseen ^= b
        comp = [b.bit_length() - 1]
        frontier = adj[comp[0]] & unseen
        while frontier:
            bb = frontier & -frontier
            frontier ^= bb
            if unseen & bb:
                unseen ^= bb
                v = bb.bit_length() - 1
                comp.append(v)
                frontier |= adj[v] & unseen
        comps.append(comp)
    return comps


def complement_components(adj, vm):
    unseen = vm
    comps = []
    while unseen:
        b = unseen & -unseen
        unseen ^= b
        comp = [b.bit_length() - 1]
        frontier = vm & ~adj[comp[0]] & unseen
        while frontier:
            bb = frontier & -frontier
            frontier ^= bb
            if unseen & bb:
                unseen ^= bb
                v = bb.bit_length() - 1
                comp.append(v)
                frontier |= vm & ~adj[v] & unseen
        comps.append(comp)
    return comps


# ------------------------------------------------------------------- solve

def _solve(adj, verts, vm, known_conn=False, known_joinfree=False):
    n = len(verts)
    if n == 1:
        return 1
    deg = [0] * len(adj)
    edges2 = 0
    b1 = b2 = -1
    d1 = d2 = -1
    dmin = n
    for v in verts:
        d = (adj[v] & vm).bit_count()
        deg[v] = d
        edges2 += d
        if d < dmin:
            dmin = d
        if d > d1:
            b2, d2 = b1, d1
            b1, d1 = v, d
        elif d > d2:
            b2, d2 = v, d
    if edges2 == n * (n - 1):
        return n
    if not known_conn and dmin * 2 <= n - 2:
        comps = components(adj, vm)
        if len(comps) > 1:
            return max(_solve(adj, c, _mask(c), known_conn=True) for c in comps)
    if not known_joinfree and d1 * 2 >= n:
        parts = complement_components(adj, vm)
        if len(parts) > 1:
            return sum(_solve(adj, p, _mask(p), known_joinfree=True) for p in parts)
    starts = [b1, b2] if b2 >= 0 else [b1]
    clique = greedy_clique(adj, vm, starts)
    lb = len(clique)
    ub = rlf(adj, verts, vm, starts[0])
    if ub == lb:
        return ub
    for k in range(ub - 1, lb - 1, -1):
        if not k_colourable(adj, verts, vm, k, clique, deg):
            return k + 1
    return lb


def chromatic_number(adj, n):
    if n == 1 or not any(adj):
        return 1
    return _solve(adj, list(range(n)), (1 << n) - 1)


def _parse_line(data):
    lines = data.splitlines()
    it = iter(lines)
    t = int(next(it))
    graphs = []
    edge = _EDGE
    for _ in range(t):
        a, b = next(it).split()
        n, m = int(a), int(b)
        adj = [0] * n
        for _ in range(m):
            u, bv, v, bu = edge[next(it)]
            adj[u] |= bv
            adj[v] |= bu
        graphs.append((adj, n))
    for extra in it:
        if extra.strip():
            raise ValueError("trailing data")
    return graphs


def _parse_token(data):
    tok = {str(i).encode(): i for i in range(1001)}
    nums = list(map(tok.__getitem__, data.split()))
    if not nums:
        return []
    t = nums[0]
    pos = 1
    graphs = []
    for _ in range(t):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        seg = nums[pos:pos + 2 * m]
        pos += 2 * m
        for u, v in zip(seg[0::2], seg[1::2]):
            adj[u] |= _BIT[v]
            adj[v] |= _BIT[u]
        graphs.append((adj, n))
    return graphs


def solve_batch(data):
    if not data.split():
        return b""
    try:
        graphs = _parse_line(data)
    except Exception:
        graphs = _parse_token(data)
    cache = {}
    out = []
    for adj, n in graphs:
        key = (n, tuple(adj))
        r = cache.get(key)
        if r is None:
            r = str(chromatic_number(adj, n))
            cache[key] = r
        out.append(r)
    return ("\n".join(out) + "\n").encode()


def main():
    gc.disable()
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "rb") as f:
            data = f.read()
        result = solve_batch(data)
        with open(sys.argv[2], "wb") as f:
            f.write(result)
        return
    names = []
    if os.path.isdir("/input"):
        names = [x for x in os.listdir("/input") if x.endswith(".in")]
    if names:
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as f:
            data = f.read()
        result = solve_batch(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "wb") as f:
            f.write(result)
    else:
        sys.stdout.buffer.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
