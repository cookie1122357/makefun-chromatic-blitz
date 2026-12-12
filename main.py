#!/usr/bin/env python3
"""Chromatic Blitz: exact chromatic number for a batch of small graphs.

Reads the batch from /input/<id>.in and writes answers to /output/<id>.out
(locally: `python3 main.py in out`, or stdin -> stdout when /input is absent).

Method, per graph (n <= 32, adjacency as bit masks):
  * split into connected components (answer = max) and complement
    components / join parts (answer = sum), recursively;
  * upper bound from DSATUR greedy, plus degree-order greedy and RLF
    when the gap to the lower bound is at least 2;
  * lower bound from greedy clique expansion, upgraded to an exact
    Tomita MCQ maximum clique on dense graphs close to the bound;
  * exact k-colourability by DSATUR branch and bound with saturation
    masks, forward checking, unused-colour symmetry breaking, a
    precoloured greedy clique, and degeneracy peeling of vertices
    whose degree is below k.  k runs from UB-1 down to LB; the first
    unsatisfiable k proves the chromatic number is k+1.
"""

import os
import sys

sys.setrecursionlimit(10000)


# ---------------------------------------------------------------- bounds

def dsatur_greedy(adj, verts):
    """Colours used by DSATUR greedy on the induced subgraph."""
    sat = {v: 0 for v in verts}
    deg = {v: (adj[v] & _mask(verts)).bit_count() for v in verts}
    left = set(verts)
    used = 0
    while left:
        v = max(left, key=lambda x: (sat[x].bit_count(), deg[x]))
        c = 0
        s = sat[v]
        while (s >> c) & 1:
            c += 1
        if c + 1 > used:
            used = c + 1
        bit = 1 << c
        nb = adj[v]
        for u in left:
            if (nb >> u) & 1:
                sat[u] |= bit
        left.discard(v)
    return used


def _mask(verts):
    m = 0
    for v in verts:
        m |= 1 << v
    return m


def degree_greedy(adj, verts):
    """Colours used by largest-degree-first greedy."""
    vm = _mask(verts)
    order = sorted(verts, key=lambda v: -(adj[v] & vm).bit_count())
    colour = {}
    used = 0
    for v in order:
        seen = 0
        nb = adj[v]
        for u, c in colour.items():
            if (nb >> u) & 1:
                seen |= 1 << c
        c = 0
        while (seen >> c) & 1:
            c += 1
        colour[v] = c
        if c + 1 > used:
            used = c + 1
    return used


def rlf(adj, verts):
    """Colours used by Recursive Largest First."""
    remaining = set(verts)
    colours = 0
    while remaining:
        colours += 1
        # seed the class with the highest-degree remaining vertex
        v = max(remaining, key=lambda x: (adj[x] & _mask(remaining)).bit_count())
        cls = {v}
        cand = {u for u in remaining if u != v and not (adj[v] >> u) & 1}
        forb = {u for u in remaining if (adj[v] >> u) & 1}
        while cand:
            # candidate adjacent to the most forbidden vertices
            u = max(cand, key=lambda x: sum(1 for w in forb if (adj[x] >> w) & 1))
            cls.add(u)
            cand.discard(u)
            new_forb = {w for w in cand if (adj[u] >> w) & 1}
            cand -= new_forb
            forb |= new_forb
        remaining -= cls
    return colours


def greedy_clique(adj, verts):
    """Largest clique found by greedy expansion from high-degree starts."""
    vm = _mask(verts)
    starts = sorted(verts, key=lambda v: -(adj[v] & vm).bit_count())[:6]
    best = []
    for s in starts:
        clique = [s]
        cand = adj[s] & vm
        while cand:
            # candidate with most neighbours inside the candidate set
            v, vdeg = -1, -1
            c = cand
            while c:
                b = c & -c
                x = b.bit_length() - 1
                d = (adj[x] & cand).bit_count()
                if d > vdeg:
                    v, vdeg = x, d
                c ^= b
            clique.append(v)
            cand &= adj[v]
        if len(clique) > len(best):
            best = clique
    return best


def max_clique_size(adj, verts, lb):
    """Exact maximum clique size (Tomita MCQ with greedy colour bound).

    Only needs to beat `lb`; returns the best size found (>= lb).
    """
    vm = _mask(verts)
    best = [lb]

    def colour_sort(cand):
        """Greedy colouring of cand; returns (order, colour bounds)."""
        order, bounds = [], []
        rest = cand
        colour = 0
        while rest:
            colour += 1
            avail = rest
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                order.append(v)
                bounds.append(colour)
                rest ^= b
                avail &= ~adj[v]
                avail ^= avail & b
        return order, bounds

    def expand(cand, depth):
        order, bounds = colour_sort(cand)
        for i in range(len(order) - 1, -1, -1):
            if depth + bounds[i] <= best[0]:
                return
            v = order[i]
            new_cand = cand & adj[v]
            if new_cand:
                expand(new_cand, depth + 1)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            cand ^= 1 << v

    expand(vm, 0)
    return best[0]


# ------------------------------------------------------------- k-colouring

def k_colourable(adj, verts, k, clique):
    """True iff the induced subgraph on verts is k-colourable."""
    # Peel vertices of degree < k: they can always be coloured last.
    alive = set(verts)
    changed = True
    while changed:
        changed = False
        vm = _mask(alive)
        for v in list(alive):
            if (adj[v] & vm).bit_count() < k:
                alive.discard(v)
                changed = True
    if not alive:
        return True
    # Each remaining component must be k-colourable on its own.
    comps = components(adj, sorted(alive))
    if len(comps) > 1:
        return all(k_colourable(adj, comp, k, []) for comp in comps)
    verts = sorted(alive)
    vm = _mask(verts)

    colour = {v: -1 for v in verts}
    sat = {v: 0 for v in verts}          # mask of colours used by neighbours
    sat_cnt = {v: 0 for v in verts}
    deg = {v: (adj[v] & vm).bit_count() for v in verts}
    used_mask = 0
    pre = [v for v in clique if v in alive]
    for c, v in enumerate(pre):
        colour[v] = c
        used_mask |= 1 << c
    for v in pre:
        bit = 1 << colour[v]
        nb = adj[v] & vm
        while nb:
            b = nb & -nb
            u = b.bit_length() - 1
            if colour[u] < 0 and not sat[u] & bit:
                sat[u] |= bit
                sat_cnt[u] += 1
                if sat_cnt[u] >= k:
                    return False
            nb ^= b
    left = len(verts) - len(pre)
    full = (1 << k) - 1

    def search(left, used_mask):
        if left == 0:
            return True
        # most saturated uncoloured vertex, degree breaks ties
        v, key = -1, (-1, -1)
        for x in verts:
            if colour[x] < 0:
                kk = (sat_cnt[x], deg[x])
                if kk > key:
                    v, key = x, kk
        avail = full & ~sat[v]
        # symmetry: of the colours used nowhere yet, try only the lowest
        fresh = avail & ~used_mask
        if fresh:
            avail &= ~fresh | (fresh & -fresh)
        nb = adj[v] & vm
        while avail:
            b = avail & -avail
            avail ^= b
            colour[v] = b.bit_length() - 1
            touched = []
            ok = True
            m = nb
            while m:
                bb = m & -m
                u = bb.bit_length() - 1
                if colour[u] < 0 and not sat[u] & b:
                    sat[u] |= b
                    sat_cnt[u] += 1
                    touched.append(u)
                    if sat_cnt[u] >= k:
                        ok = False
                        break
                m ^= bb
            if ok and search(left - 1, used_mask | b):
                return True
            for u in touched:
                sat[u] ^= b
                sat_cnt[u] -= 1
            colour[v] = -1
        return False

    return search(left, used_mask)


# -------------------------------------------------------------- components

def components(adj, verts):
    """Connected components of the induced subgraph."""
    unseen = set(verts)
    comps = []
    while unseen:
        seed = unseen.pop()
        comp = [seed]
        frontier = adj[seed]
        seen = {seed}
        while frontier:
            b = frontier & -frontier
            frontier ^= b
            v = b.bit_length() - 1
            if v in unseen:
                unseen.discard(v)
                seen.add(v)
                comp.append(v)
                frontier |= adj[v]
        comps.append(comp)
    return comps


def complement_components(adj, verts):
    """Components of the complement graph (join decomposition parts)."""
    vm = _mask(verts)
    unseen = vm
    comps = []
    while unseen:
        b = unseen & -unseen
        seed = b.bit_length() - 1
        unseen ^= b
        comp = [seed]
        frontier = vm & ~adj[seed] & unseen
        while frontier:
            bb = frontier & -frontier
            frontier ^= bb
            v = bb.bit_length() - 1
            if (unseen >> v) & 1:
                unseen ^= bb
                comp.append(v)
                frontier |= vm & ~adj[v] & unseen
        comps.append(comp)
    return comps


# ------------------------------------------------------------------- solve

def chromatic_number(adj, n):
    if n == 1:
        return 1
    verts = list(range(n))
    if not any(adj):
        return 1
    return _solve(adj, verts)


def _solve(adj, verts):
    if len(verts) == 1:
        return 1
    comps = components(adj, verts)
    if len(comps) > 1:
        return max(_solve(adj, c) for c in comps)
    parts = complement_components(adj, verts)
    if len(parts) > 1:
        return sum(_solve(adj, p) for p in parts)

    vm = _mask(verts)
    edges2 = sum((adj[v] & vm).bit_count() for v in verts)
    clique = greedy_clique(adj, verts)
    lb = len(clique)
    ub = dsatur_greedy(adj, verts)
    if ub - lb >= 2:
        ub = min(ub, degree_greedy(adj, verts))
        # RLF only pays off away from sparse graphs
        if edges2 > len(verts) * (len(verts) - 1) // 2:
            ub = min(ub, rlf(adj, verts))
    if ub == lb:
        return ub
    # exact clique bound on dense graphs that are close to decided
    if ub - lb <= 3 and edges2 * 2 > len(verts) * (len(verts) - 1) // 2:
        lb = max(lb, max_clique_size(adj, verts, lb))
        if ub == lb:
            return ub
    for k in range(ub - 1, lb - 1, -1):
        if not k_colourable(adj, verts, k, clique):
            return k + 1
    return lb


def solve_batch(data):
    nums = list(map(int, data.split()))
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
