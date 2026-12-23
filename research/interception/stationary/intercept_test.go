package main

import (
	"math"
	"math/rand"
	"testing"
)

const gx = 8000
const gy = 4500

func setup(distance, d, y int, free bool) game {
	globalCp = gameMap{{gx, gy}}
	globalNumCp = 1
	playerTimeout = [2]int{100, 100}
	var g game
	g[0] = object{p: point{gx - float64(d), gy + float64(y)}, angle: math.Pi, boosted: 1}
	if distance == 2100 {
		g[0].s.x = 170
	}
	if free {
		g[0].p = point{30000, 30000}
		g[0].s = point{}
	}
	g[2] = object{p: point{gx - float64(distance), gy}, s: point{800, 0}, boosted: 1}
	g[1].p = point{40000, 40000}
	g[3].p = point{30000, 40000}
	return g
}
func step(g *game, k, block, t, y int) {
	var m [4]playerMove
	m[0] = playerMove{target: point{0, gy}, shield: k == block}
	if k < block {
		m[0].thrust = 170
	}
	m[2] = playerMove{target: point{g[2].p.x + 100000, g[2].p.y + float64(y)}, shield: t < 0, thrust: t}
	if t == 650 {
		m[2].boost = true
		m[2].thrust = 0
	}
	if t < 0 {
		m[2].thrust = 0
	}
	contactMask = 0
	applyTurn(g, m, k-1)
}
func recovery(x int) float64 {
	if x <= 200 {
		return float64(x) / 200
	}
	if x <= 570 {
		return 1 + float64(x-200)/370
	}
	return 2 + float64(x-570)/514
}
func exact(d int) float64 { return 4 + recovery(200+d) }
func bound(d int) float64 { return 6 + float64(d-51)/374 }
func TestInterception(t *testing.T) {
	rng := rand.New(rand.NewSource(1252))
	count := 0
	for _, block := range []int{1, 2} {
		L := 500 + block*800
		base := 0.7
		if block == 2 {
			base = 1 + 500./1050
		}
		for d := 0; d <= 500; d++ {
			if block == 2 && (d < 280 || d > 299) {
				continue
			}
			for _, free := range []bool{true, false} {
				g := setup(L, d, 0, free)
				expected := exact(d) + float64(block-1)
				if free {
					expected = base
				}
				for k := 1; k <= 7; k++ {
					action := 200
					if k == block && !free {
						action = -1
					}
					step(&g, k, block, action, 0)
					if g[2].won {
						got := float64(k-1) + g[2].finishTime
						if math.Abs(got-expected) > 1e-10 {
							t.Fatal("witness", block, d, free, got, expected)
						}
						break
					}
				}
				if !g[2].won {
					t.Fatal("unfinished")
				}
				count++
			}
		}
		for sample := 0; sample < 100000; sample++ {
			d, y := rng.Intn(501), rng.Intn(81)-40
			h := 4 + recovery(d+196)
			if y == 0 {
				h = exact(d)
			}
			if block == 2 {
				d = 280 + rng.Intn(20)
				y = 0
				h = bound(d)
			}
			g := setup(L, d, y, false)
			for k := 1; k <= int(math.Ceil(h)); k++ {
				power := rng.Intn(201)
				switch rng.Intn(6) {
				case 0:
					power = -1
				case 1:
					power = 0
				case 2:
					power = 200
				}
				if k > block && sample%2 == 0 {
					power = 200
				}
				aim := rng.Intn(200001) - 100000
				if k > block && sample%2 == 0 {
					aim = 0
				}
				step(&g, k, block, power, aim)
				if k <= block && (contactMask != 0) != (k == block) {
					t.Fatal("contact", k, d, y)
				}
				if k == block {
					b := g[2]
					if power < 0 {
						if block == 1 && (b.p.x > gx-float64(d)-797 || b.s.x > 1) {
							t.Fatal("shield 1", b)
						}
						if block == 2 && (b.p.x > gx-float64(d)-781 || b.s.x > 11) {
							t.Fatal("shield 2", b)
						}
					} else {
						if block == 1 && (b.p.x > gx-float64(d)-1020 || b.s.x > -531) {
							t.Fatal("normal 1", b)
						}
						if block == 2 && (b.p.x > gx-float64(d)-1123 || b.s.x > -432) {
							t.Fatal("normal 2", b)
						}
					}
				}
				if g[2].won {
					got := float64(k-1) + g[2].finishTime
					if got+1e-9 < h {
						t.Fatal("early", block, d, y, got, h)
					}
					break
				}
			}
		}
	}
	t.Log("witness/free trajectories", count, "sampled trajectories", 200000)
}

var sink float64

func BenchmarkStrip(b *testing.B) {
	total := 0.
	for j := 0; j < b.N; j++ {
		best := 0.
		for d := 0; d <= 500; d++ {
			x := exact(d) - .7
			if x > best {
				best = x
			}
		}
		for d := 280; d <= 299; d++ {
			x := bound(d) - 1 - 500./1050
			if x > best {
				best = x
			}
		}
		total += best
	}
	sink = total
}
func TestBoost(t *testing.T) {
	rng := rand.New(rand.NewSource(126))
	for i := -2; i < 100000; i++ {
		g := setup(1300, 400, 0, i == -2)
		g[2].boosted = 0
		when := 1 + rng.Intn(5)
		for k := 1; k <= 5; k++ {
			power := rng.Intn(201)
			if k == when {
				power = 650
			} else if rng.Intn(5) == 0 {
				power = -1
			}
			aim := rng.Intn(200001) - 100000
			if i < 0 {
				aim = 0
				power = 200
				if i == -2 && k == 1 || i == -1 && k == 5 {
					power = 650
				}
				if i == -1 && k == 1 {
					power = -1
				}
			}
			step(&g, k, 1, power, aim)
			if k == 1 && i != -2 && power >= 0 && (g[2].p.x > gx-1745 || g[2].s.x > -539 || g[0].p.x < gx-277 || g[0].s.x < 120) {
				t.Fatal("boost envelope", g)
			}
			if k >= 2 && k <= 4 && contactMask != 0 {
				t.Fatal("second contact", g)
			}
			if g[2].won {
				finish := float64(k-1) + g[2].finishTime
				if i != -2 && finish < 4 || i == -2 && math.Abs(finish-700./1450) > 1e-10 || i == -1 && math.Abs(finish-4-600./650) > 1e-10 {
					t.Fatal(i, finish)
				}
				break
			}
		}
		if i < 0 && !g[2].won {
			t.Fatal("missing witness")
		}
	}
	t.Log("BOOST controls 2, sampled trajectories 100000")
}
