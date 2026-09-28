package viterbi

import (
	"errors"
	"fmt"
	"math"
)

// Common errors returned by Viterbi algorithm
var (
	ErrNoObservations     = errors.New("viterbi: no observations provided")
	ErrNoStates           = errors.New("viterbi: no states provided")
	ErrNoStartProbs       = errors.New("viterbi: no start probabilities defined")
	ErrNoValidInitStates  = errors.New("viterbi: no valid initial states (check start and emission probabilities)")
	ErrPathBroken         = errors.New("viterbi: path broken - no valid states at observation")
	ErrNoValidPath        = errors.New("viterbi: no valid path found")
	ErrInvalidProbability = errors.New("viterbi: invalid probability value")
)

type State interface {
	// IDs must be stable and unique across distinct states for deterministic ties.
	ID() int
}
type Observation interface {
	ID() int
}

type TransitionHash struct {
	From State
	To   State
}

type EmissionHash struct {
	State       State
	Observation Observation
}

type Viterbi struct {
	states                  []State
	layers                  [][]State
	observations            []Observation
	startProbabilities      map[State]float64
	emissionProbabilities   map[EmissionHash]float64
	transitionProbabilities map[TransitionHash]float64
}

type ViterbiPath struct {
	Probability float64
	Path        []State
}

type ViterbiVal struct {
	prob float64
	prev State
}

func New() *Viterbi {
	return &Viterbi{
		startProbabilities:      make(map[State]float64),
		emissionProbabilities:   make(map[EmissionHash]float64),
		transitionProbabilities: make(map[TransitionHash]float64),
	}
}

// AddState adds a state to the flat state set. All states are considered at
// every observation - classical HMM formulation, where the state space is
// shared across time. Inner loops of EvalPath iterate the full state set.
func (v *Viterbi) AddState(s State) {
	v.states = append(v.states, s)
}

// AddLayer adds the set of states valid at one observation timestep. Call
// once per observation, in the same order as AddObservation. Use this for a
// sparse trellis, which is when the set of valid states differs between
// timesteps: inner loops of EvalPath then iterate only the states of the
// current and previous layer, so the per-step cost is O(|S_t|*|S_{t-1}|)
// instead of O(|S|^2), where |S| is the union of all layers.
//
// AddState and AddLayer must not be mixed on the same instance.
func (v *Viterbi) AddLayer(states []State) {
	v.layers = append(v.layers, states)
}

func (v *Viterbi) AddObservation(obs Observation) {
	v.observations = append(v.observations, obs)
}

func (v *Viterbi) PutStartProbability(state State, val float64) {
	v.startProbabilities[state] = val
}

func (v *Viterbi) PutEmissionProbability(s State, obs Observation, val float64) {
	emKey := EmissionHash{s, obs}
	v.emissionProbabilities[emKey] = val
}

func (v *Viterbi) PutTransitionProbability(f State, t State, val float64) {
	trKey := TransitionHash{f, t}
	v.transitionProbabilities[trKey] = val
}

// EvalPath see ref bellow
// https://en.wikipedia.org/wiki/Viterbi_algorithm#Pseudocode
// When every probability is in [0;1]
func (v Viterbi) EvalPath() (ViterbiPath, error) {
	// Check for edge cases
	if len(v.observations) == 0 {
		return ViterbiPath{}, ErrNoObservations
	}
	hasLayers := len(v.layers) > 0
	if !hasLayers && len(v.states) == 0 {
		return ViterbiPath{}, ErrNoStates
	}
	if hasLayers && len(v.layers) != len(v.observations) {
		return ViterbiPath{}, fmt.Errorf("viterbi: number of layers (%d) must equal number of observations (%d)", len(v.layers), len(v.observations))
	}

	var (
		V     = make([]map[State]ViterbiVal, len(v.observations))
		path  map[State][]State
		maxPr = 0.0
	)

	// Initialize first time step
	V[0] = make(map[State]ViterbiVal)
	path = make(map[State][]State)

	// Count valid initial states
	validInitStates := 0
	initStates := v.states
	if hasLayers {
		initStates = v.layers[0]
	}
	for s := range initStates {
		st := initStates[s]
		startProb, hasStart := v.startProbabilities[st]
		if !hasStart {
			continue
		}
		// Validate probability value
		if startProb < 0 || startProb > 1 {
			return ViterbiPath{}, fmt.Errorf("%w: start probability %f for state %v", ErrInvalidProbability, startProb, st)
		}
		emissionProb, hasEmission := v.emissionProbabilities[EmissionHash{st, v.observations[0]}]
		if !hasEmission {
			continue
		}
		// Validate emission probability
		if emissionProb < 0 || emissionProb > 1 {
			return ViterbiPath{}, fmt.Errorf("%w: emission probability %f for state %v and observation %v", ErrInvalidProbability, emissionProb, st, v.observations[0])
		}
		V[0][st] = ViterbiVal{prob: startProb * emissionProb}
		path[st] = append(path[st], st)
		validInitStates++
	}

	// Check if we have any valid initial states
	if validInitStates == 0 {
		return ViterbiPath{}, ErrNoValidInitStates
	}

	for t := 1; t < len(v.observations); t++ {
		V[t] = make(map[State]ViterbiVal)
		currStates := v.states
		prevStates := v.states
		if hasLayers {
			currStates = v.layers[t]
			prevStates = v.layers[t-1]
		}
		for s1 := range currStates {
			s := currStates[s1]
			emissionProb, hasEmission := v.emissionProbabilities[EmissionHash{s, v.observations[t]}]
			if !hasEmission {
				// No emission for current state of current observation
				continue
			}
			// Validate emission probability
			if emissionProb < 0 || emissionProb > 1 {
				return ViterbiPath{}, fmt.Errorf("%w: emission probability %f for state %v and observation %v", ErrInvalidProbability, emissionProb, s, v.observations[t])
			}

			maxTransitionProbability := 0.0
			var tmpState State
			foundValidTransition := false
			for s2 := range prevStates {
				r := prevStates[s2]
				vTransition, ok := v.transitionProbabilities[TransitionHash{r, s}]
				if !ok {
					// No transition between states
					continue
				}
				// Validate transition probability
				if vTransition < 0 || vTransition > 1 {
					return ViterbiPath{}, fmt.Errorf("%w: transition probability %f from state %v to %v", ErrInvalidProbability, vTransition, r, s)
				}
				stateProb, ok := V[t-1][r]
				if !ok {
					// No probability from state to observation
					continue
				}
				transitionProbability := vTransition * stateProb.prob
				// Resolve equal prefix scores by the predecessor's stable ID.
				if !foundValidTransition || transitionProbability > maxTransitionProbability ||
					transitionProbability == maxTransitionProbability && r.ID() < tmpState.ID() {
					maxTransitionProbability = transitionProbability
					tmpState = r
					foundValidTransition = true
				}
			}
			if !foundValidTransition {
				// No valid transition found for this state
				continue
			}
			maxProbability := maxTransitionProbability * emissionProb
			V[t][s] = ViterbiVal{prob: maxProbability, prev: tmpState}
		}

		// Check if path breaks at this observation
		if len(V[t]) == 0 {
			return ViterbiPath{}, fmt.Errorf("%w at observation %d", ErrPathBroken, t)
		}
	}

	// Find the maximum probability in the last time step
	if len(V[len(V)-1]) == 0 {
		// No valid path found
		return ViterbiPath{}, ErrNoValidPath
	}

	var previous State
	foundFinalState := false
	for st, value := range V[len(V)-1] {
		// Apply the same tie rule at the terminal layer, independent of map order.
		if value.prob > maxPr || value.prob == maxPr && (!foundFinalState || st.ID() < previous.ID()) {
			maxPr = value.prob
			previous = st
			foundFinalState = true
		}
	}

	if !foundFinalState {
		return ViterbiPath{}, ErrNoValidPath
	}
	opt := []State{previous}

	// Backtrack to find the path (safe - we know all states exist)
	for t := len(V) - 2; t >= 0; t-- {
		if val, ok := V[t+1][previous]; ok {
			opt = append([]State{val.prev}, opt...)
			previous = val.prev
		} else {
			// This should not happen if algorithm is correct, but safety check
			return ViterbiPath{}, fmt.Errorf("viterbi: internal error - backtracking failed at time %d", t+1)
		}
	}

	return ViterbiPath{maxPr, opt}, nil
}

// EvalPathLogProbabilities When every probability is logarithmic
func (v Viterbi) EvalPathLogProbabilities() (ViterbiPath, error) {
	// Check for edge cases
	if len(v.observations) == 0 {
		return ViterbiPath{}, ErrNoObservations
	}
	hasLayers := len(v.layers) > 0
	if !hasLayers && len(v.states) == 0 {
		return ViterbiPath{}, ErrNoStates
	}
	if hasLayers && len(v.layers) != len(v.observations) {
		return ViterbiPath{}, fmt.Errorf("viterbi: number of layers (%d) must equal number of observations (%d)", len(v.layers), len(v.observations))
	}

	var (
		V     = make([]map[State]ViterbiVal, len(v.observations))
		path  map[State][]State
		maxPr = math.Inf(-1)
	)

	// Initialize first time step
	V[0] = make(map[State]ViterbiVal)
	path = make(map[State][]State)

	// Count valid initial states
	validInitStates := 0
	initStates := v.states
	if hasLayers {
		initStates = v.layers[0]
	}
	for s := range initStates {
		st := initStates[s]
		startProb, hasStart := v.startProbabilities[st]
		if !hasStart {
			continue
		}
		// Note: Log probabilities CAN be positive when working with probability density functions (PDFs)
		// where the density exceeds 1. This is mathematically valid and typically occurs with small
		// parameters in exponential distributions used for map matching.
		emissionProb, hasEmission := v.emissionProbabilities[EmissionHash{st, v.observations[0]}]
		if !hasEmission {
			continue
		}
		// Check for -Inf values which would break the path
		if math.IsInf(startProb, -1) || math.IsInf(emissionProb, -1) {
			continue // Skip this state but don't error - it's a valid but impossible state
		}
		V[0][st] = ViterbiVal{prob: startProb + emissionProb}
		path[st] = append(path[st], st)
		validInitStates++
	}

	// Check if we have any valid initial states
	if validInitStates == 0 {
		return ViterbiPath{}, ErrNoValidInitStates
	}

	for t := 1; t < len(v.observations); t++ {
		V[t] = make(map[State]ViterbiVal)
		currStates := v.states
		prevStates := v.states
		if hasLayers {
			currStates = v.layers[t]
			prevStates = v.layers[t-1]
		}
		for s1 := range currStates {
			s := currStates[s1]
			emissionProb, hasEmission := v.emissionProbabilities[EmissionHash{s, v.observations[t]}]
			if !hasEmission {
				// No emission for current state of current observation
				continue
			}
			// Skip if -Inf (impossible emission)
			if math.IsInf(emissionProb, -1) {
				continue
			}

			maxTransitionProbability := math.Inf(-1)
			var tmpState State
			foundValidTransition := false
			for s2 := range prevStates {
				r := prevStates[s2]
				vTransition, ok := v.transitionProbabilities[TransitionHash{r, s}]
				if !ok {
					// No transition between states
					continue
				}
				stateProb, ok := V[t-1][r]
				if !ok {
					// No probability from state to observation
					continue
				}
				// Skip if either is -Inf
				if math.IsInf(vTransition, -1) || math.IsInf(stateProb.prob, -1) {
					continue
				}
				transitionProbability := vTransition + stateProb.prob
				// Resolve equal prefix scores by the predecessor's stable ID.
				if !foundValidTransition || transitionProbability > maxTransitionProbability ||
					transitionProbability == maxTransitionProbability && r.ID() < tmpState.ID() {
					maxTransitionProbability = transitionProbability
					tmpState = r
					foundValidTransition = true
				}
			}
			if !foundValidTransition {
				// No valid transition found for this state
				continue
			}
			maxProbability := maxTransitionProbability + emissionProb
			V[t][s] = ViterbiVal{prob: maxProbability, prev: tmpState}
		}

		// Check if path breaks at this observation
		if len(V[t]) == 0 {
			return ViterbiPath{}, fmt.Errorf("%w at observation %d", ErrPathBroken, t)
		}
	}

	// Find the maximum probability in the last time step
	if len(V[len(V)-1]) == 0 {
		// No valid path found
		return ViterbiPath{}, ErrNoValidPath
	}

	var previous State
	foundFinalState := false
	for st, value := range V[len(V)-1] {
		// Apply the same tie rule at the terminal layer, independent of map order.
		if value.prob > maxPr || value.prob == maxPr && (!foundFinalState || st.ID() < previous.ID()) {
			maxPr = value.prob
			previous = st
			foundFinalState = true
		}
	}

	if !foundFinalState {
		return ViterbiPath{}, ErrNoValidPath
	}
	opt := []State{previous}

	// Backtrack to find the path (safe - we know all states exist)
	for t := len(V) - 2; t >= 0; t-- {
		if val, ok := V[t+1][previous]; ok {
			opt = append([]State{val.prev}, opt...)
			previous = val.prev
		} else {
			// This should not happen if algorithm is correct, but safety check
			return ViterbiPath{}, fmt.Errorf("viterbi: internal error - backtracking failed at time %d", t+1)
		}
	}

	return ViterbiPath{maxPr, opt}, nil
}

func printPathTable(V []map[State]ViterbiVal) {
	fmt.Printf("    ")
	for i := 0; i < len(V); i++ {
		fmt.Printf("%7d ", i)
	}
	fmt.Println("")

	for y := range V[0] {
		fmt.Printf("%.5s:  ", y)
		for t := 0; t < len(V); t++ {
			fmt.Printf("%.5f ", V[t][y].prob)
		}
		fmt.Println("")
	}
}
