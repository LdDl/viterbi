package viterbi

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// benchBuildHMM builds a synthetic HMM with numLayers timesteps, each having
// its own disjoint set of K states (sparse trellis). Transitions are defined
// only between consecutive layers: states in layer t can only transition to
// states in layer t+1.
//
// Two Viterbi instances are returned with identical probabilities:
//   - flat:    populated via AddState. EvalPath iterates the full union of
//              states (L*K) in both outer and inner loops -> O(L*(L*K)^2).
//   - layered: populated via AddLayer. EvalPath iterates only the K states
//              of the current and previous layer per step -> O(L*K^2).
//
// The flat/layered runtime ratio is therefore expected to scale like L^2.
func benchBuildHMM(numLayers, K int, seed int64) (flat *Viterbi, layered *Viterbi) {
	rng := rand.New(rand.NewSource(seed))
	layers := make([][]CustomState, numLayers)
	obs := make([]CustomObservation, numLayers)
	nextID := 0
	for t := 0; t < numLayers; t++ {
		layer := make([]CustomState, K)
		for k := 0; k < K; k++ {
			layer[k] = CustomState{Name: fmt.Sprintf("s_%d_%d", t, k), id: nextID}
			nextID++
		}
		layers[t] = layer
		obs[t] = CustomObservation{Name: fmt.Sprintf("o_%d", t), id: t}
	}

	flat = New()
	layered = New()
	for t := 0; t < numLayers; t++ {
		stSlice := make([]State, K)
		for k := 0; k < K; k++ {
			flat.AddState(layers[t][k])
			stSlice[k] = layers[t][k]
		}
		layered.AddLayer(stSlice)
	}
	for t := 0; t < numLayers; t++ {
		flat.AddObservation(obs[t])
		layered.AddObservation(obs[t])
	}

	// start probabilities on layer 0
	for k := 0; k < K; k++ {
		p := math.Log(1.0 / float64(K))
		flat.PutStartProbability(layers[0][k], p)
		layered.PutStartProbability(layers[0][k], p)
	}

	// emissions: each candidate at layer t emits obs[t]
	for t := 0; t < numLayers; t++ {
		for k := 0; k < K; k++ {
			p := -rng.Float64() * 5
			flat.PutEmissionProbability(layers[t][k], obs[t], p)
			layered.PutEmissionProbability(layers[t][k], obs[t], p)
		}
	}

	// transitions: only between layer t and layer t+1 (realistic for map matching)
	for t := 0; t < numLayers-1; t++ {
		for a := 0; a < K; a++ {
			for b := 0; b < K; b++ {
				p := -rng.Float64() * 5
				flat.PutTransitionProbability(layers[t][a], layers[t+1][b], p)
				layered.PutTransitionProbability(layers[t][a], layers[t+1][b], p)
			}
		}
	}
	return flat, layered
}

func BenchmarkEvalPathLogProbabilities(b *testing.B) {
	// sweep over graph sizes to show the L^2 scaling of the flat path
	cases := []struct {
		layers, K int
	}{
		{4, 8},
		{8, 8},
		{16, 8},
		{32, 8},
		{64, 8},
		{8, 16},
		{16, 16},
		{32, 16},
	}
	for _, c := range cases {
		flat, layered := benchBuildHMM(c.layers, c.K, 42)

		b.Run(fmt.Sprintf("flat/L=%d/K=%d", c.layers, c.K), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := flat.EvalPathLogProbabilities(); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(fmt.Sprintf("layered/L=%d/K=%d", c.layers, c.K), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := layered.EvalPathLogProbabilities(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// TestFlatAndLayeredAgree sanity-checks that both code paths produce the same
// best-path probability on the same HMM. Without this guarantee the benchmark
// would be meaningless (we could be comparing two different algorithms).
func TestFlatAndLayeredAgree(t *testing.T) {
	flat, layered := benchBuildHMM(6, 4, 7)
	fp, err := flat.EvalPathLogProbabilities()
	if err != nil {
		t.Fatalf("flat: %v", err)
	}
	lp, err := layered.EvalPathLogProbabilities()
	if err != nil {
		t.Fatalf("layered: %v", err)
	}
	if math.Abs(fp.Probability-lp.Probability) > 1e-9 {
		t.Errorf("probabilities disagree: flat=%g layered=%g", fp.Probability, lp.Probability)
	}
	if len(fp.Path) != len(lp.Path) {
		t.Errorf("path length disagree: flat=%d layered=%d", len(fp.Path), len(lp.Path))
	}
	for i := range fp.Path {
		if fp.Path[i].ID() != lp.Path[i].ID() {
			t.Errorf("path[%d] disagree: flat=%d layered=%d", i, fp.Path[i].ID(), lp.Path[i].ID())
		}
	}
}
