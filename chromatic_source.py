#!/usr/bin/env python3
"""Chromatic Blitz: exact chromatic number for a batch of small graphs.

Reads the batch from /input/<id>.in and writes answers to /output/<id>.out
(locally: `python3 main.py in out`, or stdin -> stdout when /input is absent).

Method, per graph (n <= 32, adjacency as bit masks):
  * identical graphs in a batch are solved once (exact adjacency cache);
  * split into connected components (answer = max) and complement
    components / join parts (answer = sum), recursively, with mask BFS;
    degree gates skip scans that almost never split (min degree at
    least 0.3n, resp. max degree below 0.7n), and children of a split
    inherit what is already known;
  * per leaf, vertex degrees are computed once and shared by the RLF
    upper bound (forbidden-count selection, colour classes seeded in
    static degree order), the greedy-clique lower bound (second start
    only when the gap is at least 2) and the exact search;
  * exact k-colourability by 4-plane bit-parallel DSATUR branch and
    bound: saturation counts of all vertices are packed in four bit
    planes, so assigning a colour increments every newly saturated
    neighbour with a parallel adder, singleton (forced) vertices are
    an equality mask over the planes, and the max-saturation
    candidate mask is found by plane refinement.  Also: precoloured
    greedy clique, fresh-colour symmetry breaking, and degeneracy
    peeling of vertices whose degree is below k (skipped when the
    leaf min degree already reaches k).  k runs from UB-1 down to LB;
    the first unsatisfiable k proves the chromatic number is k+1.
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


def rlf(adj, verts, vm, first_seed=-1, order=None):
    """Recursive Largest First, mask based, forbidden-count selection."""
    remaining = vm
    colours = 0
    oi = 0
    while remaining:
        colours += 1
        if first_seed >= 0:
            seed, first_seed = first_seed, -1
        else:
            while not (remaining >> order[oi]) & 1:
                oi += 1
            seed = order[oi]
        cls = 1 << seed
        cand = remaining & ~adj[seed] & ~cls
        forb = remaining & adj[seed]
        while cand:
            if not forb or not cand & (cand - 1):
                u = (cand & -cand).bit_length() - 1
                cls |= 1 << u
                cand &= ~adj[u] & ~(1 << u)
                forb |= adj[u] & remaining
                continue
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
            if not cand & (cand - 1):
                v = cand.bit_length() - 1
                clique.append(v)
                break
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


def k_colourable(adj, verts, vm, k, clique, deg0, min_deg=0):
    """True iff induced subgraph on verts (mask vm) is k-colourable.

    4-plane bit-parallel DSATUR: saturation counts of all vertices are
    packed in four bit planes (bit v of plane i = bit i of the count of
    distinct colours adjacent to v), so assigning a colour increments
    every newly saturated neighbour with a parallel adder, the
    max-saturation candidate mask is found by plane refinement, and
    singleton (forced) vertices are an equality mask over the planes.
    plane[c] = mask of vertices adjacent to colour c.  Used colours are
    always a prefix 0..used_n-1 (fresh-colour symmetry breaking).
    """
    deg = deg0
    alive = vm
    if min_deg < k:
        deg = deg0[:]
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
                for cm in comps:
                    c = _verts(cm)
                    sub_deg = [0] * len(adj)
                    for v in c:
                        sub_deg[v] = (adj[v] & cm).bit_count()
                    if not k_colourable(adj, c, cm, k, (), sub_deg):
                        return False
                return True
            vm = alive
    plane = [0] * k
    p0 = p1 = p2 = p3 = 0
    uncol = vm
    used_n = 0
    for v in clique:
        if not (vm >> v) & 1:
            continue
        c = used_n
        used_n += 1
        uncol ^= 1 << v
        newly = adj[v] & uncol & ~plane[c]
        if newly:
            plane[c] |= newly
            if k >= 16:
                newly &= ~(p0 & p1 & p2 & p3)
            carry = p0 & newly; p0 ^= newly
            carry2 = p1 & carry; p1 ^= carry
            carry3 = p2 & carry2; p2 ^= carry2; p3 ^= carry3
    if used_n == k:
        if k <= 16:
            if uncol & ~((p0 ^ -(k & 1)) | (p1 ^ -((k >> 1) & 1)) |
                          (p2 ^ -((k >> 2) & 1)) | (p3 ^ -((k >> 3) & 1))):
                return False
        else:
            conf = uncol
            for pl in plane:
                conf &= pl
            if conf:
                return False
    if not uncol:
        return True
    km1 = k - 1
    b0 = km1 & 1; b1 = (km1 >> 1) & 1; b2 = (km1 >> 2) & 1; b3 = (km1 >> 3) & 1
    pm = -1 if k <= 16 else 0

    def search(uncol, used_n, p0, p1, p2, p3,
               plane=plane, adj=adj, deg=deg, k=k, b0=b0, b1=b1, b2=b2, b3=b3, pm=pm):
        stack = []
        while True:
            s = (uncol & pm & (p0 if b0 else ~p0) & (p1 if b1 else ~p1)
                 & (p2 if b2 else ~p2) & (p3 if b3 else ~p3))
            if not s:
                break
            v = (s & -s).bit_length() - 1
            c = 0
            while (plane[c] >> v) & 1:
                c += 1
            uncol ^= 1 << v
            if c == used_n:
                used_n += 1
            if not uncol:
                return True
            newly = adj[v] & uncol & ~plane[c]
            if newly:
                if newly & s:
                    for cc, nw in stack:
                        plane[cc] ^= nw
                    return False
                plane[c] |= newly
                stack.append((c, newly))
                if k >= 16:
                    newly &= ~(p0 & p1 & p2 & p3)
                carry = p0 & newly; p0 ^= newly
                carry2 = p1 & carry; p1 ^= carry
                carry3 = p2 & carry2; p2 ^= carry2; p3 ^= carry3
        cand = uncol
        t = cand & p3
        if t:
            cand = t
        t = cand & p2
        if t:
            cand = t
        t = cand & p1
        if t:
            cand = t
        t = cand & p0
        if t:
            cand = t
        if cand & (cand - 1):
            v, bd, m = -1, -1, cand
            while m:
                b = m & -m
                m ^= b
                x = b.bit_length() - 1
                d = deg[x]
                if d > bd:
                    v, bd = x, d
        else:
            v = (cand & -cand).bit_length() - 1
        uncol2 = uncol ^ (1 << v)
        if not uncol2:
            return True
        for c in [c for c in range(used_n + (used_n < k)) if not (plane[c] >> v) & 1]:
            newly = adj[v] & uncol2 & ~plane[c]
            plane[c] |= newly
            undo = newly
            if newly:
                if k >= 16:
                    newly &= ~(p0 & p1 & p2 & p3)
                carry = p0 & newly; q0 = p0 ^ newly
                carry2 = p1 & carry; q1 = p1 ^ carry
                carry3 = p2 & carry2; q2 = p2 ^ carry2; q3 = p3 ^ carry3
            else:
                q0, q1, q2, q3 = p0, p1, p2, p3
            if search(uncol2, used_n + (c == used_n), q0, q1, q2, q3):
                return True
            plane[c] ^= undo
        for cc, nw in stack:
            plane[cc] ^= nw
        return False

    return search(uncol, used_n, p0, p1, p2, p3)


# -------------------------------------------------------------- components

def components(adj, vm):
    """Connected component masks of the induced subgraph on vm."""
    unseen = vm
    comps = []
    while unseen:
        b = unseen & -unseen
        unseen ^= b
        comp = b
        frontier = adj[b.bit_length() - 1] & unseen
        while frontier:
            comp |= frontier
            unseen &= ~frontier
            nxt = 0
            m = frontier
            while m:
                bb = m & -m
                m ^= bb
                nxt |= adj[bb.bit_length() - 1]
            frontier = nxt & unseen
        comps.append(comp)
    return comps


def complement_components(adj, vm):
    """Component masks of the complement graph (join parts)."""
    unseen = vm
    comps = []
    while unseen:
        b = unseen & -unseen
        unseen ^= b
        comp = b
        frontier = vm & ~adj[b.bit_length() - 1] & unseen
        while frontier:
            comp |= frontier
            unseen &= ~frontier
            inter = vm
            m = frontier
            while m:
                bb = m & -m
                m ^= bb
                inter &= adj[bb.bit_length() - 1]
            frontier = unseen & ~inter
        comps.append(comp)
    return comps


def _verts(cm):
    verts = []
    while cm:
        b = cm & -cm
        cm ^= b
        verts.append(b.bit_length() - 1)
    return verts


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
    if not known_conn and dmin * 10 < 3 * n:
        comps = components(adj, vm)
        if len(comps) > 1:
            return max(_solve(adj, _verts(cm), cm, known_conn=True) for cm in comps)
    if not known_joinfree and d1 * 10 >= 7 * n:
        parts = complement_components(adj, vm)
        if len(parts) > 1:
            return sum(_solve(adj, _verts(cm), cm, known_joinfree=True) for cm in parts)
    starts = [b1, b2] if b2 >= 0 else [b1]
    ub = rlf(adj, verts, vm, starts[0], sorted(verts, key=deg.__getitem__, reverse=True))
    if ub <= 2:
        return ub
    clique = greedy_clique(adj, vm, starts[:1])
    if ub - len(clique) >= 2 and b2 >= 0:
        c2 = greedy_clique(adj, vm, starts[1:])
        if len(c2) > len(clique):
            clique = c2
    lb = len(clique)
    if ub == lb:
        return ub
    for k in range(ub - 1, lb - 1, -1):
        if not k_colourable(adj, verts, vm, k, clique, deg, dmin):
            return k + 1
    return lb


def chromatic_number(adj, n):
    if n == 1 or not any(adj):
        return 1
    return _solve(adj, list(range(n)), (1 << n) - 1)


def _parse_line(data):
    lines = data.splitlines()
    t = int(lines[0])
    pos = 1
    graphs = []
    edge = _EDGE
    for _ in range(t):
        a, b = lines[pos].split()
        pos += 1
        n, m = int(a), int(b)
        if pos + m > len(lines):
            raise ValueError("short input")
        adj = [0] * n
        for line in lines[pos:pos + m]:
            u, bv, v, bu = edge[line]
            adj[u] |= bv
            adj[v] |= bu
        pos += m
        graphs.append((adj, n))
    for extra in lines[pos:]:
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
        key = tuple(adj)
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
