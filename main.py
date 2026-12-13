#!/usr/bin/env python3
"""Chromatic Blitz: exact chromatic number for a batch of small graphs.

Reads the batch from /input/<id>.in and writes answers to /output/<id>.out
(locally: `python3 main.py in out`, or stdin -> stdout when /input is absent).

Method, per graph (n <= 32, adjacency as bit masks):
  * split into connected components (answer = max) and complement
    components / join parts (answer = sum), recursively; children of a
    split inherit what is already known (a component is connected, a
    join part is complement-connected) so no decomposition is repeated;
  * per leaf, vertex degrees and the degree order are computed once and
    shared by the clique lower bound, the greedy upper bounds and the
    exact search; restricted neighbour lists for the leaf are built once
    from the masks instead of testing membership on every visit;
  * upper bound from RLF greedy first (forbidden-count selection), plus
    DSATUR greedy (bitplane saturation updates) only when the gap to the
    lower bound is at least 2;
  * lower bound from greedy clique expansion (top-2 degree starts);
  * exact k-colourability by DSATUR branch and bound with saturation
    masks, singleton propagation, forward checking, unused-colour
    symmetry breaking, a precoloured greedy clique, and degeneracy
    peeling of vertices whose degree is below k.  When peeling removes
    nothing the leaf is already known connected, so the component check
    inside the search is skipped.  k runs from UB-1 down to LB; the first
    unsatisfiable k proves the chromatic number is k+1.
"""

import os
import sys

sys.setrecursionlimit(10000)
_TOK = {str(i).encode(): i for i in range(1001)}
_BIT = [1 << i for i in range(64)]


# ---------------------------------------------------------------- bounds

def dsatur_greedy(adj, verts, vm, deg):
    sat = [0] * len(adj)
    sat_cnt = [0] * len(adj)
    plane = [0] * 64
    left = list(verts)
    uncol = vm
    used = 0
    while left:
        bi, bsc, bdeg = 0, -1, -1
        i = 0
        for x in left:
            sc = sat_cnt[x]
            if sc > bsc or (sc == bsc and deg[x] > bdeg):
                bi, bsc, bdeg = i, sc, deg[x]
            i += 1
        v = left[bi]
        left[bi] = left[-1]
        left.pop()
        uncol ^= 1 << v
        s = sat[v]
        c = 0
        while (s >> c) & 1:
            c += 1
        if c >= used:
            used = c + 1
        bit = 1 << c
        newly = adj[v] & uncol & ~plane[c]
        plane[c] |= newly
        m = newly
        while m:
            b = m & -m
            m ^= b
            u = b.bit_length() - 1
            sat[u] |= bit
            sat_cnt[u] += 1
    return used


def rlf(adj, verts, vm):
    """Recursive Largest First, mask based, forbidden-count selection."""
    remaining = vm
    colours = 0
    while remaining:
        colours += 1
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

def k_colourable(adj, rnbrs, verts, vm, k, clique, deg0):
    """True iff the induced subgraph on verts (mask vm) is k-colourable.

    rnbrs[v] lists neighbours of v inside vm; deg0 is the shared degree
    array for vm.  verts is a connected leaf.
    """
    deg = deg0[:]
    alive = vm
    queue = [v for v in verts if deg[v] < k]
    qi = 0
    while qi < len(queue):
        v = queue[qi]
        qi += 1
        if not (alive >> v) & 1:
            continue
        alive ^= 1 << v
        for u in rnbrs[v]:
            if (alive >> u) & 1:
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
                sub_rnbrs = [None] * len(adj)
                sub_deg = [0] * len(adj)
                for v in c:
                    sub_deg[v] = (adj[v] & cm).bit_count()
                    sub_rnbrs[v] = [u for u in rnbrs[v] if (cm >> u) & 1]
                if not k_colourable(adj, sub_rnbrs, c, cm, k, (), sub_deg):
                    return False
            return True
        verts = []
        m = alive
        while m:
            b = m & -m
            m ^= b
            verts.append(b.bit_length() - 1)
        vm = alive
        # deg already holds degrees inside alive from peeling
    colour = [-1] * len(adj)
    sat = [0] * len(adj)
    sat_cnt = [0] * len(adj)
    used_mask = 0
    pre = [v for v in clique if (vm >> v) & 1]
    for c, v in enumerate(pre):
        colour[v] = c
        used_mask |= 1 << c
    for v in pre:
        bit = 1 << colour[v]
        for u in rnbrs[v]:
            if (vm >> u) & 1 and colour[u] < 0 and not sat[u] & bit:
                sat[u] |= bit
                sat_cnt[u] += 1
                if sat_cnt[u] >= k:
                    return False
    full = (1 << k) - 1
    uncoloured = [x for x in verts if colour[x] < 0]
    pos = [-1] * len(adj)
    for i, x in enumerate(uncoloured):
        pos[x] = i

    def search(left, used_mask, fq):
        # singleton propagation: vertices with sat_cnt == k-1 are forced
        prop_assigned = []
        prop_touched = []  # encoded (u << 6) | colour
        qi = 0
        conflict = False
        while qi < len(fq) and not conflict:
            v = fq[qi]
            qi += 1
            if colour[v] >= 0 or sat_cnt[v] != k - 1:
                continue
            b = full & ~sat[v]
            c = b.bit_length() - 1
            colour[v] = c
            used_mask |= b
            i = pos[v]
            last = uncoloured[-1]
            uncoloured[i] = last
            pos[last] = i
            uncoloured.pop()
            pos[v] = -1
            prop_assigned.append(v)
            left -= 1
            for u in rnbrs[v]:
                if (vm >> u) & 1 and colour[u] < 0 and not sat[u] & b:
                    sat[u] |= b
                    sat_cnt[u] += 1
                    prop_touched.append((u << 6) | c)
                    if sat_cnt[u] >= k:
                        conflict = True
                        break
                    if sat_cnt[u] == k - 1:
                        fq.append(u)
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
            if fresh:  # symmetry: only the lowest never-used colour
                avail &= ~fresh | (fresh & -fresh)
            while avail:
                b = avail & -avail
                avail ^= b
                colour[v] = b.bit_length() - 1
                touched = []
                child_fq = []
                ok = True
                for u in rnbrs[v]:
                    if (vm >> u) & 1 and colour[u] < 0 and not sat[u] & b:
                        sat[u] |= b
                        sat_cnt[u] += 1
                        touched.append(u)
                        if sat_cnt[u] >= k:
                            ok = False
                            break
                        if sat_cnt[u] == k - 1:
                            child_fq.append(u)
                if ok and search(left - 1, used_mask | b, child_fq):
                    return True
                for u in touched:
                    sat[u] ^= b
                    sat_cnt[u] -= 1
                colour[v] = -1
            pos[v] = len(uncoloured)
            uncoloured.append(v)
        for item in prop_touched:
            sat[item >> 6] ^= 1 << (item & 63)
            sat_cnt[item >> 6] -= 1
        for x in prop_assigned:
            colour[x] = -1
            pos[x] = len(uncoloured)
            uncoloured.append(x)
        return False

    init_fq = [x for x in uncoloured if sat_cnt[x] == k - 1]
    return search(len(verts) - len(pre), used_mask, init_fq)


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
    if len(verts) == 1:
        return 1
    if not known_conn:
        comps = components(adj, vm)
        if len(comps) > 1:
            return max(_solve(adj, c, _mask(c), known_conn=True) for c in comps)
    if not known_joinfree:
        parts = complement_components(adj, vm)
        if len(parts) > 1:
            return sum(_solve(adj, p, _mask(p), known_joinfree=True) for p in parts)

    n = len(verts)
    deg = [0] * len(adj)
    edges2 = 0
    for v in verts:
        d = (adj[v] & vm).bit_count()
        deg[v] = d
        edges2 += d
    if edges2 == n * (n - 1):  # complete graph
        return n
    order = sorted(verts, key=lambda v: -deg[v])
    clique = greedy_clique(adj, vm, order)
    lb = len(clique)
    ub = rlf(adj, verts, vm)
    if ub - lb >= 2:
        ub = min(ub, dsatur_greedy(adj, verts, vm, deg))
    if ub == lb:
        return ub
    rnbrs = [None] * len(adj)
    for v in verts:
        lst = []
        m = adj[v] & vm
        while m:
            b = m & -m
            m ^= b
            lst.append(b.bit_length() - 1)
        rnbrs[v] = lst
    for k in range(ub - 1, lb - 1, -1):
        if not k_colourable(adj, rnbrs, verts, vm, k, clique, deg):
            return k + 1
    return lb


def chromatic_number(adj, n):
    if n == 1 or not any(adj):
        return 1
    return _solve(adj, list(range(n)), (1 << n) - 1)


def solve_batch(data):
    nums = list(map(_TOK.__getitem__, data.split()))
    if not nums:
        return b""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        seg = nums[pos:pos + 2 * m]
        pos += 2 * m
        for u, v in zip(seg[0::2], seg[1::2]):
            adj[u] |= _BIT[v]
            adj[v] |= _BIT[u]
        out.append(str(chromatic_number(adj, n)))
    return ("\n".join(out) + "\n").encode()


def main():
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
