package viterbi

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"testing"
)

type tieState int

func (state tieState) ID() int {
	return int(state)
}

type tieObservation int

func (obs tieObservation) ID() int {
	return int(obs)
}

type tieModel struct {
	layers      [][]State
	starts      map[State]float64
	emissions   map[EmissionHash]float64
	transitions map[TransitionHash]float64
}

func (model tieModel) decoder(flat bool, permutation int) *Viterbi {
	v := New()
	for i, layer := range model.layers {
		states := append([]State(nil), layer...)
		if permutation&(1<<uint(i)) != 0 {
			for a, b := 0, len(states)-1; a < b; a, b = a+1, b-1 {
				states[a], states[b] = states[b], states[a]
			}
		}
		if flat {
			for _, state := range states {
				v.AddState(state)
			}
		} else {
			v.AddLayer(states)
		}
		v.AddObservation(tieObservation(i))
	}
	for state, score := range model.starts {
		v.PutStartProbability(state, score)
	}
	for pair, score := range model.emissions {
		v.PutEmissionProbability(pair.State, pair.Observation, score)
	}
	for pair, score := range model.transitions {
		v.PutTransitionProbability(pair.From, pair.To, score)
	}
	return v
}

func evaluateTieModel(v *Viterbi, logarithmic bool) (ViterbiPath, error) {
	if logarithmic {
		return v.EvalPathLogProbabilities()
	}
	return v.EvalPath()
}

func reverseIDsLess(a, b []State) bool {
	for i := len(a) - 1; i >= 0; i-- {
		if a[i].ID() != b[i].ID() {
			return a[i].ID() < b[i].ID()
		}
	}
	return false
}

// exhaustiveTiePath enumerates complete paths without merging their prefixes.
func exhaustiveTiePath(model tieModel, logarithmic bool) (ViterbiPath, bool) {
	var best ViterbiPath
	found := false
	var visit func([]State, float64)
	combine := func(a, b float64) float64 {
		if logarithmic {
			return a + b
		}
		return a * b
	}
	visit = func(path []State, score float64) {
		time := len(path)
		if time == len(model.layers) {
			if !found || score > best.Probability || score == best.Probability && reverseIDsLess(path, best.Path) {
				best = ViterbiPath{Probability: score, Path: append([]State(nil), path...)}
				found = true
			}
			return
		}
		for _, state := range model.layers[time] {
			emission, exists := model.emissions[EmissionHash{state, tieObservation(time)}]
			if !exists || logarithmic && math.IsInf(emission, -1) {
				continue
			}
			var incoming float64
			if time == 0 {
				incoming, exists = model.starts[state]
			} else {
				var transition float64
				transition, exists = model.transitions[TransitionHash{path[time-1], state}]
				if logarithmic && math.IsInf(transition, -1) {
					continue
				}
				incoming = combine(transition, score)
			}
			if exists && !(logarithmic && math.IsInf(incoming, -1)) {
				visit(append(path, state), combine(incoming, emission))
			}
		}
	}
	visit(nil, 0)
	return best, found
}

func newTieModel(mask, weights int, logarithmic bool) tieModel {
	model := tieModel{
		layers: [][]State{{tieState(7), tieState(1)}, {tieState(8), tieState(2)}, {tieState(9), tieState(3)}},
		starts: make(map[State]float64), emissions: make(map[EmissionHash]float64), transitions: make(map[TransitionHash]float64),
	}
	// Integer logarithms and dyadic probabilities make these short paths exact in float64.
	value := func(exponent int) float64 {
		if logarithmic {
			return -float64(exponent)
		}
		return math.Ldexp(1, -exponent)
	}
	for time, layer := range model.layers {
		for index, state := range layer {
			model.emissions[EmissionHash{state, tieObservation(time)}] = value(weights * (time + index) % 3)
			if time == 0 {
				model.starts[state] = value(weights * index)
			}
		}
	}
	bit := 0
	for time := 1; time < len(model.layers); time++ {
		for _, from := range model.layers[time-1] {
			for _, to := range model.layers[time] {
				if mask&(1<<uint(bit)) != 0 {
					model.transitions[TransitionHash{from, to}] = value(weights * (bit + 1) % 3)
				}
				bit++
			}
		}
	}
	return model
}

func TestViterbiTiesAgainstEnumeration(t *testing.T) {
	for _, logarithmic := range []bool{false, true} {
		for _, flat := range []bool{false, true} {
			t.Run(fmt.Sprintf("log=%v/flat=%v", logarithmic, flat), func(t *testing.T) {
				for _, weights := range []int{0, 1} {
					for mask := 0; mask < 256; mask++ {
						model := newTieModel(mask, weights, logarithmic)
						want, exists := exhaustiveTiePath(model, logarithmic)
						for permutation := 0; permutation < 8; permutation++ {
							got, err := evaluateTieModel(model.decoder(flat, permutation), logarithmic)
							if !exists {
								if !errors.Is(err, ErrPathBroken) {
									t.Fatalf("mask=%d permutation=%d: expected broken path, got %v", mask, permutation, err)
								}
								continue
							}
							if err != nil || !reflect.DeepEqual(got, want) {
								t.Fatalf("weights=%d mask=%d permutation=%d: got %+v error=%v, want %+v", weights, mask, permutation, got, err, want)
							}
						}
					}
				}
			})
		}
	}
}

func TestViterbiTieDoesNotOverrideStrictScore(t *testing.T) {
	for _, logarithmic := range []bool{false, true} {
		for _, flat := range []bool{false, true} {
			t.Run(fmt.Sprintf("log=%v/flat=%v", logarithmic, flat), func(t *testing.T) {
				low, high := tieState(1), tieState(9)
				identity, worse, better := 1.0, math.Nextafter(1, 0), 1.0
				if logarithmic {
					identity, worse, better = 0, math.Nextafter(-1, -2), -1
				}
				model := tieModel{
					layers: [][]State{{low, high}}, starts: map[State]float64{low: worse, high: better},
					emissions: map[EmissionHash]float64{{low, tieObservation(0)}: identity, {high, tieObservation(0)}: identity},
				}
				for permutation := 0; permutation < 2; permutation++ {
					got, err := evaluateTieModel(model.decoder(flat, permutation), logarithmic)
					if err != nil || got.Probability != better || len(got.Path) != 1 || got.Path[0] != high {
						t.Fatalf("got %+v error=%v, want state 9 with strictly better score %g", got, err, better)
					}
				}
			})
		}
	}
}
