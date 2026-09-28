[![GoDoc](https://godoc.org/github.com/golang/gddo?status.svg)](https://godoc.org/github.com/LdDl/viterbi)
[![Build Status](https://travis-ci.com/LdDl/viterbi.svg?branch=master)](https://travis-ci.com/LdDl/viterbi)

# viterbi

## Table of Contents

- [About](#about)
- [Tie-breaking](#tie-breaking)
- [Installation](#installation)
- [Usage](#usage)
- [Reference](#reference)

## About
Implementation of Viterbi algorithm.
There are two "path" evaluators: [classic](viterbi_test.go#L59) and [logarithmic](viterbi_test.go#L59) (when you don't want underflow).

I prefer to use logarithmic evaluator in applied tasks such as map matching problem (with usage of Hidden Markov Model)

Two ways to register states:
- `AddState(s)` - classical HMM, state space is shared across all timesteps. Inner loops of `EvalPath` iterate the full state set: $O(T \cdot |S|^2)$.
- `AddLayer(states)` - call once per observation, for a sparse trellis (the set of valid states differs between timesteps). Inner loops iterate only the current and previous layer: $O\left(\sum_{t=1}^{T-1} |S_t| \cdot |S_{t-1}|\right)$. For $T$ layers with $K$ candidates each and disjoint per-layer sets this is $O(T \cdot K^2)$ instead of $O(T \cdot (T \cdot K)^2) = O(T^3 \cdot K^2)$.

`AddState` and `AddLayer` must not be mixed on the same instance.

## Tie-breaking

Both `EvalPath` and `EvalPathLogProbabilities` use the smaller `State.ID()` when computed predecessor scores are exactly equal, and the same rule when choosing among equally scored terminal states. IDs must be stable and unique across distinct states. For fixed IDs and valid scores without NaN, the choice is independent of state insertion and map iteration order. No tolerance or perturbation is added to a score.

With exact additive scores, this selects the smallest optimal ID sequence when compared from the last state backwards. The same interpretation holds for exact strictly positive probability products. Floating-point rounding, underflow, or zero probability factors can make unequal prefixes indistinguishable later, after one was discarded. Therefore the implementation resolves ties at the stored dynamic-programming comparisons; it does not promise the smallest key among every complete path with the same rounded final value.

## Installation
```go
go get github.com/LdDl/viterbi
```

## Usage
You can see how to use library in test section: [classic](viterbi_test.go#L26), [logarithmic](viterbi_test.go#L90), [sparse trellis via AddLayer](viterbi_bench_test.go)


## Reference
https://en.wikipedia.org/wiki/Viterbi_algorithm
