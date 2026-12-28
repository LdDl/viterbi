package viterbi

import (
	"fmt"
	"testing"
)

type backtrackingMode struct {
	name        string
	logarithmic bool
	layered     bool
}

type backtrackingFixture struct {
	decoder *Viterbi
	want    ViterbiPath
}

func newBacktrackingFixture(length int, mode backtrackingMode) backtrackingFixture {
	v := New()
	states := []State{
		&CustomState{Name: "a", id: 97},
		&CustomState{Name: "b", id: 3},
		&CustomState{Name: "c", id: 42},
	}
	start, transition := 0.5, 1.0
	if mode.logarithmic {
		start, transition = -1, 0
	}
	for _, state := range states {
		if !mode.layered {
			v.AddState(state)
		}
		v.PutStartProbability(state, start)
		for _, to := range states {
			v.PutTransitionProbability(state, to, transition)
		}
	}
	want := ViterbiPath{Probability: start, Path: make([]State, length)}
	for i := 0; i < length; i++ {
		// Reuse states across nonconsecutive observations, with IDs unrelated to time.
		state := states[(i+i/3)%len(states)]
		obs := CustomObservation{id: i}
		v.AddObservation(obs)
		if mode.layered {
			v.AddLayer(states)
		}
		emission := 1.0
		if mode.logarithmic {
			emission = -float64(i%3 + 1)
			want.Probability += emission
		} else {
			if i == 0 {
				emission = 0.5
			}
			want.Probability *= emission
		}
		// Only this state emits the observation, so the complete path is prescribed.
		v.PutEmissionProbability(state, obs, emission)
		want.Path[i] = state
	}
	return backtrackingFixture{decoder: v, want: want}
}

func (mode backtrackingMode) evaluate(v *Viterbi) (ViterbiPath, error) {
	if mode.logarithmic {
		return v.EvalPathLogProbabilities()
	}
	return v.EvalPath()
}

func TestBacktrackingPreservesSequence(t *testing.T) {
	modes := []backtrackingMode{
		{name: "probability/flat"},
		{name: "probability/layered", layered: true},
		{name: "log/flat", logarithmic: true},
		{name: "log/layered", logarithmic: true, layered: true},
	}
	for _, mode := range modes {
		for _, length := range []int{1, 2, 17, 257, 2048} {
			t.Run(fmt.Sprintf("%s/length=%d", mode.name, length), func(t *testing.T) {
				fixture := newBacktrackingFixture(length, mode)
				var previous []State
				for run := 0; run < 2; run++ {
					got, err := mode.evaluate(fixture.decoder)
					if err != nil {
						t.Fatal(err)
					}
					if got.Probability != fixture.want.Probability || len(got.Path) != length {
						t.Fatalf("score=%g length=%d, want score=%g length=%d", got.Probability, len(got.Path), fixture.want.Probability, length)
					}
					for i, state := range fixture.want.Path {
						// Check the original state objects, not just their IDs.
						if got.Path[i] != state {
							t.Fatalf("path[%d]=%v, want %v", i, got.Path[i], state)
						}
					}
					if previous != nil && previous[0] != nil {
						t.Fatal("a later evaluation modified the earlier result slice")
					}
					// A returned path must not alias the decoder's state or layer slices.
					got.Path[0] = nil
					previous = got.Path
				}
			})
		}
	}
}
