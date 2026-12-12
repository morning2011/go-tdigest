package tdigest

import (
	"math"
	"testing"
)

// TestCDFTwoSeparateClusters guards against the regression where a digest
// made of two well-separated observation clusters produced a CDF that
// already reached 1 in the gap between the clusters and returned negative
// probabilities for queries below the observed range.
func TestCDFTwoSeparateClusters(t *testing.T) {
	td := uncheckedNew(Compression(100))
	if err := td.AddWeighted(0, 1000); err != nil {
		t.Fatal(err)
	}
	if err := td.AddWeighted(100, 1000); err != nil {
		t.Fatal(err)
	}

	if td.summary.Len() != 2 {
		t.Fatalf("expected two centroids, got %d", td.summary.Len())
	}

	const tolerance = 1e-12

	// Queries below the observed range must never yield negative values.
	for _, x := range []float64{-1000, -100, -10, -1} {
		if got := td.CDF(x); got != 0 {
			t.Errorf("CDF(%v) below the observed range = %v, want 0", x, got)
		}
	}

	// Queries at or above the observed range must not exceed 1.
	for _, x := range []float64{100, 101, 1000} {
		if got := td.CDF(x); got != 1 {
			t.Errorf("CDF(%v) at/above the observed range = %v, want 1", x, got)
		}
	}

	// Equal-weight clusters: the midpoint between them must hold half of
	// the mass, within one part in a trillion.
	if got := td.CDF(50); math.Abs(got-0.5) > tolerance {
		t.Errorf("CDF(50) = %.12f, want 0.5 within %g", got, tolerance)
	}
}

// TestCDFMonotonicAndBounded sweeps queries across the whole range and
// asserts the CDF stays within [0, 1] and never decreases.
func TestCDFMonotonicAndBounded(t *testing.T) {
	td := uncheckedNew(Compression(100))
	if err := td.AddWeighted(0, 1000); err != nil {
		t.Fatal(err)
	}
	if err := td.AddWeighted(100, 1000); err != nil {
		t.Fatal(err)
	}

	previous := 0.0
	for x := -50.0; x <= 150.0; x += 0.25 {
		got := td.CDF(x)
		if math.IsNaN(got) || got < 0 || got > 1 {
			t.Fatalf("CDF(%v) = %v is outside [0, 1]", x, got)
		}
		if got < previous {
			t.Fatalf("CDF not monotonic at %v: %.12f < previous %.12f", x, got, previous)
		}
		previous = got
	}

	if previous != 1 {
		t.Fatalf("CDF above the range = %v, want 1", previous)
	}
}

// TestCDFUnequalClusters verifies that clusters keep contributing
// according to their actual weights and the CDF only reaches 1 once all
// observed mass has been accumulated.
func TestCDFUnequalClusters(t *testing.T) {
	td := uncheckedNew(Compression(100))
	if err := td.AddWeighted(0, 100); err != nil {
		t.Fatal(err)
	}
	if err := td.AddWeighted(100, 300); err != nil {
		t.Fatal(err)
	}

	if td.summary.Len() != 2 {
		t.Fatalf("expected two centroids, got %d", td.summary.Len())
	}

	const tolerance = 1e-12

	if got := td.CDF(-1); got != 0 {
		t.Errorf("CDF(-1) = %v, want 0", got)
	}
	if got := td.CDF(101); got != 1 {
		t.Errorf("CDF(101) = %v, want 1", got)
	}

	// At the boundary between the two centroid intervals (the midpoint 50)
	// the first cluster's whole mass (100 out of 400) has accumulated.
	if got := td.CDF(50); math.Abs(got-0.25) > tolerance {
		t.Errorf("CDF(50) = %.12f, want 0.25 within %g", got, tolerance)
	}

	// Sweep for bounds and monotonicity with the uneven weighting.
	previous := 0.0
	for x := -50.0; x <= 150.0; x += 0.5 {
		got := td.CDF(x)
		if math.IsNaN(got) || got < 0 || got > 1 {
			t.Fatalf("CDF(%v) = %v is outside [0, 1]", x, got)
		}
		if got < previous {
			t.Fatalf("CDF not monotonic at %v: %.12f < previous %.12f", x, got, previous)
		}
		previous = got
	}
	if previous != 1 {
		t.Fatalf("CDF above the range = %v, want 1", previous)
	}
}

// TestCDFMonotonicOnContinuousDigest exercises the same guarantees on a
// digest with many centroids produced from continuous data, including
// after compression.
func TestCDFMonotonicOnContinuousDigest(t *testing.T) {
	td := uncheckedNew(Compression(20))
	for i := 0; i < 5000; i++ {
		// Two distant uniform bands so a large gap remains in the summary.
		x := float64(i%100) * 0.01
		if i >= 2500 {
			x += 1000
		}
		if err := td.Add(x); err != nil {
			t.Fatal(err)
		}
	}
	if err := td.Compress(); err != nil {
		t.Fatal(err)
	}

	previous := 0.0
	for x := -10.0; x <= 1100.0; x += 0.7 {
		got := td.CDF(x)
		if math.IsNaN(got) || got < 0 || got > 1 {
			t.Fatalf("CDF(%v) = %v is outside [0, 1]", x, got)
		}
		if got < previous {
			t.Fatalf("CDF not monotonic at %v: %.12f < previous %.12f", x, got, previous)
		}
		previous = got
	}
	if previous != 1 {
		t.Fatalf("CDF above the range = %v, want 1", previous)
	}
}
