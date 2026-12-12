package tdigest

import (
	"math"
	"testing"
)

func TestCDFEdgeCases(t *testing.T) {
	// Hand-built summary with duplicate means (zero-width interval).
	td := &TDigest{
		summary: &summary{
			means:  []float64{0, 0, 100},
			counts: []uint64{500, 500, 1000},
		},
		compression: 100,
		count:       2000,
		rng:         newLocalRNG(1),
	}

	previous := 0.0
	for x := -10.0; x <= 110.0; x += 0.5 {
		got := td.CDF(x)
		if math.IsNaN(got) || got < 0 || got > 1 {
			t.Fatalf("duplicate means: CDF(%v) = %v outside [0,1]", x, got)
		}
		if got < previous {
			t.Fatalf("duplicate means: CDF not monotonic at %v", x)
		}
		previous = got
	}
	if previous != 1 {
		t.Fatalf("duplicate means: final CDF = %v, want 1", previous)
	}
	if got := td.CDF(50); math.Abs(got-0.5) > 1e-12 {
		t.Errorf("duplicate means: CDF(50) = %v, want 0.5", got)
	}

	// Digest assembled through Merge of two single-cluster digests.
	a := uncheckedNew(Compression(100))
	b := uncheckedNew(Compression(100))
	_ = a.AddWeighted(0, 1000)
	_ = b.AddWeighted(100, 1000)
	if err := a.Merge(b); err != nil {
		t.Fatal(err)
	}
	if got := a.CDF(50); math.Abs(got-0.5) > 1e-12 {
		t.Errorf("merged: CDF(50) = %v, want 0.5", got)
	}
	if a.CDF(-5) != 0 || a.CDF(105) != 1 {
		t.Errorf("merged: range bounds wrong: %v %v", a.CDF(-5), a.CDF(105))
	}
}
