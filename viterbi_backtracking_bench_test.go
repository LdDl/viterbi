package viterbi

import (
	"fmt"
	"testing"
)

func BenchmarkEvalLongPath(b *testing.B) {
	modes := []backtrackingMode{
		{name: "probability", layered: true},
		{name: "log", logarithmic: true, layered: true},
	}
	for _, mode := range modes {
		for _, length := range []int{16, 256, 4096} {
			b.Run(fmt.Sprintf("%s/length=%d", mode.name, length), func(b *testing.B) {
				fixture := newBacktrackingFixture(length, mode)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					got, err := mode.evaluate(fixture.decoder)
					if err != nil {
						b.Fatal(err)
					}
					if len(got.Path) != length || got.Probability != fixture.want.Probability {
						b.Fatal("unexpected path length or score")
					}
				}
			})
		}
	}
}
