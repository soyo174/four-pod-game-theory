"""Exact one-pair tests for the ordered threshold family. Coordinates are 1-based."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from typing import Iterator

HALF = F(1, 2)


@dataclass(frozen=True)
class Probe:
    j: int
    k: int
    mode: str
    weight_j: F

    def low_probability(self, i: int) -> F:
        """Probability of choosing the two low thrusts, conditional on record i."""
        if self.mode == "baseline":
            return HALF
        if self.mode == "favor":
            return (1 - self.weight_j + int(i == self.j)) / 2
        if self.mode == "minus":
            return F((i - self.j) % 2)
        if self.mode == "plus":
            m = int(1 / self.weight_j)
            return F(int(i == self.j or ((i - self.j) % 2 and i != self.j % m + 1)))
        raise ValueError(self.mode)

    def expected(self) -> F:
        if self.k not in (self.j, self.j - 1):
            raise ValueError("not a test from the verification schedule")
        if self.k == self.j - 1:
            return HALF
        return HALF + self.weight_j * self.low_probability(self.j)


def schedule(weights, allow_empty: bool = False) -> Iterator[Probe]:
    """Pass a positive list of rational probabilities, not simulated win fractions."""
    w = tuple(map(F, weights))
    if len(w) < 2 or min(w) <= 0 or sum(w) != 1:
        raise ValueError("expected at least two positive rational probabilities summing to one")
    for j, p in enumerate(w, start=1):
        if not allow_empty:
            yield Probe(j, j, "baseline", p)
        elif j > 1:
            yield Probe(j, j-1, "baseline", p)
        yield Probe(j, j, "favor", p)


def uniform_schedule(m: int, allow_empty=False, pure=False) -> Iterator[Probe]:
    """O(1) generator state even when m is 64,811,368."""
    if m < 2 or (pure and (m % 2 or allow_empty)):
        raise ValueError("pure probes require even m and nonempty tests")
    p = F(1, m)
    for j in range(1, m+1):
        if pure:
            yield Probe(j, j, "minus", p)
            yield Probe(j, j, "plus", p)
        else:
            if not allow_empty:
                yield Probe(j, j, "baseline", p)
            elif j > 1:
                yield Probe(j, j-1, "baseline", p)
            yield Probe(j, j, "favor", p)


def guaranteed_fraction(eta):
    """Budget fraction guaranteed by the two deterministic tests of section 5.4."""
    eta = F(eta)
    if not 0 <= eta <= F(1, 8):
        raise ValueError("eta must be between 0 and 1/8")
    def f(t):
        return t*t / (t*t + (1-t)**2)
    return 1 - (f(2*eta) + f(4*eta)) / 2


def check():
    """Test the schedules and the exact witnesses used in the query lower bound."""
    tested = indistinguishable = unique = 0
    for m in range(2, 13):
        ix = range(1, m+1)
        w = [F(2*i, m*(m+1)) for i in ix]
        for empty in (False, True):
            queries = list(schedule(w, empty))
            assert len(queries) == 2*m - int(empty)
            assert list(schedule([F(1,m)]*m, empty)) == list(uniform_schedule(m, empty))
            for test in queries:
                assert sum(w[i-1]*test.low_probability(i) for i in ix) == HALF
                true = sum(w[i-1]*test.low_probability(i) for i in ix if test.j <= i <= test.k)
                assert test.expected() == HALF + true
                tested += 1
        if m%2 == 0:
            for test in uniform_schedule(m, pure=True):
                z = [test.low_probability(i) for i in ix]
                assert set(z) == {0, 1} and sum(z) == m//2
                assert test.expected() == HALF + z[test.j-1]/m
                tested += 1
        # A single test with first threshold j>=2 can be fooled in each case.
        for j in range(2, m+1):
            for k in ix:
                for alpha, beta in ((0, F(1,2)), (F(1,3), 0), (F(7,11), F(3,7)), (1,1)):
                    a, b = w[j-1]*alpha, w[j-2]*beta
                    x, y = (F(1), F(0)) if k < j or not a else (b, a)
                    assert 0 <= x <= 1 and 0 <= y <= 1 and x+y > 0
                    for h in ix:
                        lost = int(j <= h)
                        added = int(j-1 <= h)
                        if h == k:
                            assert -x*a*lost + y*b*added == 0
                        # Compare both modifications to the original threshold rows.
                        for u in ix:
                            assert (int(u <= j <= h) - int(u <= j-1 and j <= h)
                                    == (u == j)*lost)
                            assert (int(u <= j and j-1 <= h) - int(u <= j-1 <= h)
                                    == (u == j)*added)
                    indistinguishable += 1
        for j,k in product(ix,repeat=2):
            assert int(j <= 1 <= k)-int(j <= 1 and 2 <= k) == int(j == k == 1)
            if j <= k:
                assert int(j <= 2 and 1 <= k)-int(j <= 2 <= k) == int(j == k == 1)
        # After the negative empty tests, all surviving probabilities have u<=v.
        for i in ix:
            pay = {(u,v):sum(w[i-1]*t.low_probability(i) for t in queries
                              if t.j == t.k and u >= t.j and v <= t.k)
                   for u,v in product(ix,repeat=2) if u<=v}
            assert [q for q,val in pay.items() if val == max(pay.values())] == [(i,i)]
            unique += 1
    assert guaranteed_fraction(0) == 1
    assert guaranteed_fraction(F(1,100)) > F(9989,10000)
    return dict(test_descriptors=tested, cancellation_cases=indistinguishable,
                unique_best_rows=unique, fraction_at_one_percent=str(guaranteed_fraction(F(1,100))))


if __name__ == "__main__":
    import json
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    print(json.dumps(check(), indent=2))
