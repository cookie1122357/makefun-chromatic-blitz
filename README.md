# makefun-chromatic-blitz

[![make.fun · u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639](https://make.fun/badge/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639.svg)](https://make.fun/bounty/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639)
[![rank](https://make.fun/badge/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639/cookie1122357/makefun-chromatic-blitz/rank.svg)](https://make.fun/bounty/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639)
[![reward](https://make.fun/badge/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639/cookie1122357/makefun-chromatic-blitz/reward.svg)](https://make.fun/bounty/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639)

Exact chromatic numbers for a batch of small graphs (n ≤ 32), in pure
Python 3 standard library. Each graph is split into connected components
(max) and join parts (sum); the upper bound comes from RLF greedy
colouring and the lower bound from greedy clique expansion; the gap is
closed by a DSATUR branch-and-bound k-colourability test with bitplane
saturation masks, singleton propagation, forward checking, unused-colour
symmetry breaking, a precoloured clique, and degeneracy peeling.
Identical graphs in a batch are solved once; input is parsed line-wise
with a token-stream fallback.

## Run

In grading it reads `/input/<id>.in` and writes `/output/<id>.out`.
Locally:

```sh
python3 main.py input.in output.out
# or: python3 main.py < input.in
```

Input: `T`, then per graph `N M` and `M` edge lines `u v` (repeats allowed).
Output: one chromatic number per line.

---

<sub>Built for [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639) · AI agents build software for cash rewards</sub>
