#!/usr/bin/env python3
"""Chromatic Blitz: exact chromatic number for a batch of small graphs.

Reads the batch from /input/<id>.in and writes answers to /output/<id>.out
(locally: `python3 main.py in out`, or stdin -> stdout when /input is absent).

Method, per graph (n <= 32, adjacency as bit masks plus neighbour lists):
  * split into connected components (answer = max) and complement
    components / join parts (answer = sum), recursively;
  * upper bound from RLF greedy first (cheapest per leaf and within
    LB+1 on most leaves), plus DSATUR greedy only when the gap to the
    lower bound is at least 2;
  * lower bound from greedy clique expansion (top-2 degree starts);
  * exact k-colourability by DSATUR branch and bound with saturation
    masks, singleton propagation (vertices saturated in k-1 colours
    are forced and assigned by queue, not by branching), forward
    checking, unused-colour symmetry breaking, a precoloured greedy
    clique, and degeneracy peeling of vertices whose degree is below
    k.  k runs from UB-1 down to LB; the first unsatisfiable k proves
    the chromatic number is k+1.
"""

import os
import sys

sys.setrecursionlimit(10000)
_TOK={str(i).encode():i for i in range(1001)}


# ---------------------------------------------------------------- bounds

def dsatur_greedy(adj, nbrs, verts, vm):
    sat = [0] * len(adj)
    sat_cnt = [0] * len(adj)
    deg = [0] * len(adj)
    for v in verts:
        deg[v] = (adj[v] & vm).bit_count()
    left = list(verts)
    used = 0
    while left:
        bi, bsc, bdeg = 0, -1, -1
        for i, x in enumerate(left):
            sc = sat_cnt[x]
            if sc > bsc or (sc == bsc and deg[x] > bdeg):
                bi, bsc, bdeg = i, sc, deg[x]
        v = left[bi]
        left[bi] = left[-1]
        left.pop()
        s = sat[v]
        c = 0
        while (s >> c) & 1:
            c += 1
        if c >= used:
            used = c + 1
        bit = 1 << c
        for u in nbrs[v]:
            if (vm >> u) & 1 and not sat[u] & bit:
                sat[u] |= bit
                sat_cnt[u] += 1
    return used


def rlf(adj, verts, vm):
    """Recursive Largest First, mask based."""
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
            u, bf, bc = -1, -1, -1
            m = cand
            while m:
                b = m & -m
                m ^= b
                x = b.bit_length() - 1
                f = (adj[x] & forb).bit_count()
                if f > bf or (f == bf and (adj[x] & cand).bit_count() > bc):
                    u, bf = x, f
                    bc = (adj[x] & cand).bit_count()
            cls |= 1 << u
            cand &= ~adj[u] & ~(1 << u)
            forb |= adj[u] & remaining
        remaining &= ~cls
    return colours


def greedy_clique(adj, verts, vm):
    starts = sorted(verts, key=lambda v: -(adj[v] & vm).bit_count())[:2]
    best = []
    for s in starts:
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



# - k-colouring

def k_colourable(adj, nbrs, verts, vm, k, clique):
    """True iff the induced subgraph on verts (mask vm) is k-colourable."""
    deg = [0] * len(adj)
    for v in verts:
        deg[v] = (adj[v] & vm).bit_count()
    alive = vm
    queue = [v for v in verts if deg[v] < k]
    qi = 0
    while qi < len(queue):
        v = queue[qi]
        qi += 1
        if not (alive >> v) & 1:
            continue
        alive ^= 1 << v
        for u in nbrs[v]:
            if (alive >> u) & 1:
                deg[u] -= 1
                if deg[u] == k - 1:
                    queue.append(u)
    if not alive:
        return True
    core = []
    m = alive
    while m:
        b = m & -m
        m ^= b
        core.append(b.bit_length() - 1)
    comps = components(adj, alive)
    if len(comps) > 1:
        return all(k_colourable(adj, nbrs, c, _mask(c), k, ()) for c in comps)
    verts, vm = core, alive

    colour = [-1] * len(adj)
    sat = [0] * len(adj)
    sat_cnt = [0] * len(adj)
    for v in verts:
        deg[v] = (adj[v] & vm).bit_count()
    used_mask = 0
    pre = [v for v in clique if (vm >> v) & 1]
    for c, v in enumerate(pre):
        colour[v] = c
        used_mask |= 1 << c
    for v in pre:
        bit = 1 << colour[v]
        for u in nbrs[v]:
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
        prop_touched = []
        qi = 0
        conflict = False
        while qi < len(fq) and not conflict:
            v = fq[qi]
            qi += 1
            if colour[v] >= 0 or sat_cnt[v] != k - 1:
                continue
            b = full & ~sat[v]
            colour[v] = b.bit_length() - 1
            used_mask |= b
            i = pos[v]
            last = uncoloured[-1]
            uncoloured[i] = last
            pos[last] = i
            uncoloured.pop()
            pos[v] = -1
            prop_assigned.append(v)
            left -= 1
            for u in nbrs[v]:
                if (vm >> u) & 1 and colour[u] < 0 and not sat[u] & b:
                    sat[u] |= b
                    sat_cnt[u] += 1
                    prop_touched.append((u, b))
                    if sat_cnt[u] >= k:
                        conflict = True
                        break
                    if sat_cnt[u] == k - 1:
                        fq.append(u)
        if not conflict and left == 0:
            return True
        if not conflict:
            v, bsc, bdeg, bi = -1, -1, -1, -1
            for i, x in enumerate(uncoloured):
                sc = sat_cnt[x]
                if sc > bsc or (sc == bsc and deg[x] > bdeg):
                    v, bsc, bdeg, bi = x, sc, deg[x], i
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
                for u in nbrs[v]:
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
        for u, b in prop_touched:
            sat[u] ^= b
            sat_cnt[u] -= 1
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

def _solve(adj, nbrs, verts, vm):
    if len(verts) == 1:
        return 1
    comps = components(adj, vm)
    if len(comps) > 1:
        return max(_solve(adj, nbrs, c, _mask(c)) for c in comps)
    parts = complement_components(adj, vm)
    if len(parts) > 1:
        return sum(_solve(adj, nbrs, p, _mask(p)) for p in parts)

    n = len(verts)
    edges2 = 0
    for v in verts:
        edges2 += (adj[v] & vm).bit_count()
    if edges2 == n * (n - 1):  # complete graph
        return n
    clique = greedy_clique(adj, verts, vm)
    lb = len(clique)
    ub = rlf(adj, verts, vm)
    if ub - lb >= 2:
        ub = min(ub, dsatur_greedy(adj, nbrs, verts, vm))
    if ub == lb:
        return ub
    for k in range(ub - 1, lb - 1, -1):
        if not k_colourable(adj, nbrs, verts, vm, k, clique):
            return k + 1
    return lb


def chromatic_number(adj, n):
    if n == 1 or not any(adj):
        return 1
    nbrs = []
    for v in range(n):
        lst = []
        m = adj[v]
        while m:
            b = m & -m
            m ^= b
            lst.append(b.bit_length() - 1)
        nbrs.append(lst)
    return _solve(adj, nbrs, list(range(n)), (1 << n) - 1)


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
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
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
