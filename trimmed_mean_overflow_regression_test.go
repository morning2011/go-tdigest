package tdigest

import (
	"math"
	"math/big"
	"testing"
)

// Regression tests for TrimmedMean numerical stability with observations
// near the extremes of the float64 range.
//
// The bug: the previous implementation accumulated `count * mean` in a
// plain float64 sum. With ten finite observations near 1e308 the products
// and their sum overflowed to +Inf (and mixed signs produced Inf + -Inf =
// NaN), even though the physical trimmed mean is itself a finite,
// representable value around 1e308. The fix normalizes each centroid's
// contribution by its share of the included weight and uses compensated
// summation, so the result is scale-independent and never overflows while
// the true mean stays representable.

type tmRegTerm struct {
	mean  float64
	count uint64
}

func tmRegFinite(f float64) bool {
	return !math.IsNaN(f) && !math.IsInf(f, 0)
}

// tmRegRelativeError returns |got-want|/|want|. A zero reference only has a
// meaningful error when got is also exactly zero.
func tmRegRelativeError(got, want float64) float64 {
	if want == 0 {
		if got == 0 {
			return 0
		}
		return math.Inf(1)
	}
	return math.Abs(got-want) / math.Abs(want)
}

func tmRegHandBuilt(means []float64, counts []uint64, total uint64) *TDigest {
	return &TDigest{
		summary: &summary{
			means:  append([]float64(nil), means...),
			counts: append([]uint64(nil), counts...),
		},
		compression: 100,
		count:       total,
		rng:         newLocalRNG(1),
	}
}

func tmRegTerms(td *TDigest) []tmRegTerm {
	var terms []tmRegTerm
	td.ForEachCentroid(func(mean float64, count uint64) bool {
		terms = append(terms, tmRegTerm{mean: mean, count: count})
		return true
	})
	return terms
}

// tmRegBigTrimmedMean is an independent high-precision reference for the
// count-overlap trimmed expectation: each centroid is a block of `count`
// identical observations at its mean, and the trim window
// [p1*total, p2*total] overlaps blocks proportionally.
func tmRegBigTrimmedMean(terms []tmRegTerm, total uint64, p1, p2 float64) *big.Float {
	const prec = uint(220)
	bf := func(f float64) *big.Float {
		return new(big.Float).SetPrec(prec).SetFloat64(f)
	}
	ui := func(n uint64) *big.Float {
		return new(big.Float).SetPrec(prec).SetUint64(n)
	}

	low := new(big.Float).SetPrec(prec).Mul(bf(p1), ui(total))
	high := new(big.Float).SetPrec(prec).Mul(bf(p2), ui(total))

	var sum, weightSum, current big.Float
	for _, term := range terms {
		next := new(big.Float).SetPrec(prec).Add(&current, ui(term.count))

		start := new(big.Float).SetPrec(prec)
		if current.Cmp(low) > 0 {
			start.Set(&current)
		} else {
			start.Set(low)
		}
		end := new(big.Float).SetPrec(prec)
		if next.Cmp(high) < 0 {
			end.Set(next)
		} else {
			end.Set(high)
		}
		weight := new(big.Float).SetPrec(prec).Sub(end, start)
		if weight.Sign() > 0 {
			contribution := new(big.Float).SetPrec(prec).Mul(weight, bf(term.mean))
			sum.Add(&sum, contribution)
			weightSum.Add(&weightSum, weight)
		}
		current.Set(next)
	}
	if weightSum.Sign() == 0 {
		return new(big.Float).SetPrec(prec)
	}
	return new(big.Float).SetPrec(prec).Quo(&sum, &weightSum)
}

func tmRegBigRelativeError(got float64, want *big.Float) float64 {
	const prec = uint(220)
	g := new(big.Float).SetPrec(prec).SetFloat64(got)
	diff := new(big.Float).SetPrec(prec).Sub(g, want)
	diff.Abs(diff)
	den := new(big.Float).SetPrec(prec).Abs(want)
	if den.Sign() == 0 {
		if diff.Sign() == 0 {
			return 0
		}
		return math.Inf(1)
	}
	err, _ := new(big.Float).SetPrec(prec).Quo(diff, den).Float64()
	return err
}

// The exact reported failure: ten finite observations close to 1e308 must
// yield a finite trimmed mean with <= 1e-14 relative error, and changing
// the unit (scaling every observation by the same factor) must return the
// same physical average up to that tolerance.
func TestTrimmedMeanTenHugeObservations(t *testing.T) {
	observations := []float64{
		1.00e308, 1.01e308, 1.02e308, 1.03e308, 1.04e308,
		1.05e308, 1.06e308, 1.07e308, 1.08e308, 1.09e308,
	}
	percentiles := [][2]float64{
		{0, 1}, {0.1, 0.9}, {0.2, 0.8}, {0.25, 0.75},
		{0, 0.5}, {0.5, 1}, {0.1, 0.7}, {0.3, 0.9},
	}
	scales := []float64{1, 1e-10, 1e-50, 1e-100, 1e-200, 1e-300}

	referenceAtUnit := map[[2]float64]float64{}
	for _, p := range percentiles {
		td := uncheckedNew(Compression(100))
		for _, v := range observations {
			if err := td.Add(v); err != nil {
				t.Fatal(err)
			}
		}
		got := td.TrimmedMean(p[0], p[1])
		if !tmRegFinite(got) {
			t.Fatalf("unit scale: TrimmedMean(%v,%v) = %v, want finite", p[0], p[1], got)
		}
		want := tmRegBigTrimmedMean(tmRegTerms(td), td.Count(), p[0], p[1])
		if err := tmRegBigRelativeError(got, want); err > 1e-14 {
			wantF, _ := want.Float64()
			t.Fatalf("unit scale p=%v: rel err %.3e (got=%v want=%v)", p, err, got, wantF)
		}
		referenceAtUnit[p] = got
	}

	for _, scale := range scales[1:] {
		for _, p := range percentiles {
			td := uncheckedNew(Compression(100))
			for _, v := range observations {
				if err := td.Add(v * scale); err != nil {
					t.Fatal(err)
				}
			}
			got := td.TrimmedMean(p[0], p[1])
			if !tmRegFinite(got) {
				t.Fatalf("scale=%g p=%v: got non-finite %v", scale, p, got)
			}

			want := tmRegBigTrimmedMean(tmRegTerms(td), td.Count(), p[0], p[1])
			if err := tmRegBigRelativeError(got, want); err > 1e-14 {
				wantF, _ := want.Float64()
				t.Fatalf("scale=%g p=%v: rel err %.3e (got=%v want=%v)", scale, p, err, got, wantF)
			}

			// Unit-change invariance: expressing the same observations in a
			// different unit scales the answer by `scale`; compare the
			// rescaled result against the unscaled digest's answer.
			physical := got / scale
			base := referenceAtUnit[p]
			if err := tmRegRelativeError(physical, base); err > 1e-14 {
				t.Fatalf("scale=%g p=%v: unit change not invariant, got/scale=%v vs unit=%v (rel err %.3e)",
					scale, p, physical, base, err)
			}
		}
	}
}

// Values at the very top of the float64 range: the true trimmed mean is
// itself MaxFloat64 and must stay finite and exact-ish. Legal observation
// values must never be truncated or clamped.
func TestTrimmedMeanNearMaxFloat64(t *testing.T) {
	td := tmRegHandBuilt(
		[]float64{math.MaxFloat64, math.MaxFloat64},
		[]uint64{2, 2},
		4,
	)
	got := td.TrimmedMean(0, 1)
	if !tmRegFinite(got) {
		t.Fatalf("MaxFloat64 centroids: got %v, want finite", got)
	}
	if err := tmRegRelativeError(got, math.MaxFloat64); err > 1e-14 {
		t.Fatalf("MaxFloat64 centroids: got=%v want=%v rel err=%.3e", got, math.MaxFloat64, err)
	}

	// Ten distinct observations just below MaxFloat64 through the public Add
	// path, with several trim ranges.
	values := make([]float64, 10)
	for i := range values {
		values[i] = math.MaxFloat64 * (0.99 + float64(i)*0.001)
	}
	for _, p := range [][2]float64{{0, 1}, {0.1, 0.9}, {0.25, 0.75}, {0.5, 1}} {
		d := uncheckedNew(Compression(100))
		for _, v := range values {
			if err := d.Add(v); err != nil {
				t.Fatal(err)
			}
		}
		got := d.TrimmedMean(p[0], p[1])
		if !tmRegFinite(got) {
			t.Fatalf("near-Max Add p=%v: got %v non-finite", p, got)
		}
		want := tmRegBigTrimmedMean(tmRegTerms(d), d.Count(), p[0], p[1])
		if err := tmRegBigRelativeError(got, want); err > 1e-14 {
			wantF, _ := want.Float64()
			t.Fatalf("near-Max Add p=%v: rel err %.3e got=%v want=%v", p, err, got, wantF)
		}
	}
}

// A trim boundary falling inside a centroid must keep the overlapping
// partial count weighted at that centroid's mean. These hand-built digests
// make the partial weights exact and also overflow the old formula.
func TestTrimmedMeanBoundaryInsideCentroid(t *testing.T) {
	cases := []struct {
		name   string
		means  []float64
		counts []uint64
		total  uint64
		p1, p2 float64
		want   float64 // hard-coded physical expectation
	}{
		{
			name:   "half of each of two huge centroids",
			means:  []float64{1.0e308, 1.2e308},
			counts: []uint64{10, 10},
			total:  20,
			p1:     0.25, p2: 0.75,
			want: 1.1e308,
		},
		{
			name:   "both boundaries inside one centroid",
			means:  []float64{1.0e308},
			counts: []uint64{10},
			total:  10,
			p1:     0.2, p2: 0.8,
			want: 1.0e308,
		},
		{
			name:   "lower boundary cuts first centroid",
			means:  []float64{1.0e308, 1.1e308},
			counts: []uint64{10, 10},
			total:  20,
			p1:     0.1, p2: 0.2,
			want: 1.0e308,
		},
		{
			name:   "upper boundary cuts second centroid",
			means:  []float64{1.0e308, 1.1e308},
			counts: []uint64{10, 10},
			total:  20,
			p1:     0.4, p2: 0.6,
			want: 1.05e308,
		},
		{
			name:   "unequal counts and fractional overlaps",
			means:  []float64{1.5e308, 1.6e308, 1.7e308},
			counts: []uint64{7, 13, 5},
			total:  25,
			p1:     0.1, p2: 0.9,
			want: 0, // checked against the big reference below
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			td := tmRegHandBuilt(tc.means, tc.counts, tc.total)
			got := td.TrimmedMean(tc.p1, tc.p2)
			if !tmRegFinite(got) {
				t.Fatalf("got non-finite %v", got)
			}

			wantBig := tmRegBigTrimmedMean(tmRegTerms(td), td.Count(), tc.p1, tc.p2)
			if err := tmRegBigRelativeError(got, wantBig); err > 1e-14 {
				wantF, _ := wantBig.Float64()
				t.Fatalf("vs high-precision reference: rel err %.3e got=%v want=%v", err, got, wantF)
			}

			if tc.want != 0 {
				if err := tmRegRelativeError(got, tc.want); err > 1e-14 {
					t.Fatalf("got=%v want=%v rel err=%.3e", got, tc.want, err)
				}
			}

			// The partial-contribution meaning must survive a unit change too.
			const scale = 1e-250
			scaledMeans := make([]float64, len(tc.means))
			for i, m := range tc.means {
				scaledMeans[i] = m * scale
			}
			scaledTD := tmRegHandBuilt(scaledMeans, tc.counts, tc.total)
			scaledGot := scaledTD.TrimmedMean(tc.p1, tc.p2)
			if !tmRegFinite(scaledGot) {
				t.Fatalf("scaled digest returned non-finite %v", scaledGot)
			}
			if err := tmRegRelativeError(scaledGot/scale, got); err > 1e-14 {
				t.Fatalf("unit change broke partial semantics: scaled/scale=%v vs %v (rel err %.3e)",
					scaledGot/scale, got, err)
			}
		})
	}
}

// Mixed positive/negative observations must cancel through the same
// partial-contribution computation. Overflowed products used to turn the
// cancellation into NaN; the fixed computation stays finite and accurate.
func TestTrimmedMeanMixedSignCancellation(t *testing.T) {
	// Exact +/- sign mirrors with large per-centroid counts: the weighted
	// sum cancels exactly to zero.
	td := tmRegHandBuilt(
		[]float64{-1.7e308, 1.7e308},
		[]uint64{10, 10},
		20,
	)
	got := td.TrimmedMean(0, 1)
	if !tmRegFinite(got) || got != 0 {
		t.Fatalf("exact sign cancellation: got=%v finite=%v, want 0", got, tmRegFinite(got))
	}

	// Near-cancellation with a small residual: accuracy must stay within the
	// 1e-14 bound against the high-precision reference.
	near := tmRegHandBuilt(
		[]float64{-1.70e308, 1.71e308},
		[]uint64{10, 10},
		20,
	)
	gotNear := near.TrimmedMean(0, 1)
	if !tmRegFinite(gotNear) {
		t.Fatalf("near cancellation returned non-finite %v", gotNear)
	}
	wantNear := tmRegBigTrimmedMean(tmRegTerms(near), near.Count(), 0, 1)
	if err := tmRegBigRelativeError(gotNear, wantNear); err > 1e-14 {
		wantF, _ := wantNear.Float64()
		t.Fatalf("near cancellation: rel err %.3e got=%v want=%v", err, gotNear, wantF)
	}

	// End-to-end through Add with ten interleaved-sign huge observations.
	mixed := []float64{
		1.70e308, -1.70e308, 1.71e308, -1.71e308, 1.72e308,
		-1.72e308, 1.73e308, -1.73e308, 1.74e308, -1.74e308,
	}
	for _, scale := range []float64{1, 1e-200, 1e-100} {
		d := uncheckedNew(Compression(100))
		for _, v := range mixed {
			if err := d.Add(v * scale); err != nil {
				t.Fatal(err)
			}
		}
		got := d.TrimmedMean(0, 1)
		if !tmRegFinite(got) {
			t.Fatalf("mixed Add scale=%g: got non-finite %v", scale, got)
		}
		want := tmRegBigTrimmedMean(tmRegTerms(d), d.Count(), 0, 1)
		if err := tmRegBigRelativeError(got, want); err > 1e-14 {
			wantF, _ := want.Float64()
			t.Fatalf("mixed Add scale=%g: rel err %.3e got=%v want=%v", scale, err, got, wantF)
		}
	}
}

// The empty digest and the parameter validation contract are unchanged.
func TestTrimmedMeanRegressionCornerAndPanics(t *testing.T) {
	empty := uncheckedNew(Compression(100))
	if got := empty.TrimmedMean(0, 1); got != 0 {
		t.Fatalf("empty digest TrimmedMean(0,1) = %v, want 0", got)
	}

	td := uncheckedNew(Compression(100))
	if err := td.Add(1); err != nil {
		t.Fatal(err)
	}
	if got := td.TrimmedMean(0, 1); got != 1 {
		t.Fatalf("single observation: got %v, want 1", got)
	}

	for _, tc := range [][2]float64{{-0.1, 1}, {0, 1.1}, {0.5, 0.5}, {0.8, 0.2}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("TrimmedMean(%v,%v) did not panic", tc[0], tc[1])
				}
			}()
			_ = td.TrimmedMean(tc[0], tc[1])
		}()
	}
}
