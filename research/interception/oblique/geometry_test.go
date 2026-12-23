package main

import (
	"math"
	"math/rand"
	"testing"
)

func trial(h, k int, free bool) game {
	globalCp = gameMap{{8000, 4500}}
	globalNumCp = 1
	playerTimeout = [2]int{100, 100}
	var g game
	g[0] = object{p: point{7670, 4700}, s: point{-float64(h), -float64(k)}, boosted: 1}
	if free {
		g[0].p = point{28000, 18000}
	}
	g[2] = object{p: point{6300, 4500}, s: point{800, 0}, boosted: 1}
	g[1].p = point{38000, 39000}
	g[3].p = point{48000, 49000}
	return g
}
func tick(g *game, i, power int, dx, dy float64) {
	var m [4]playerMove
	m[0] = playerMove{target: point{0, 4500}, shield: i == 1}
	m[2] = playerMove{target: point{g[2].p.x + dx, g[2].p.y + dy}, shield: power < 0, thrust: max(0, power)}
	contactMask = 0
	applyTurn(g, m, i-1)
}
func witness(h, k int, free bool, dy float64) float64 {
	g := trial(h, k, free)
	for i := 1; i <= 10; i++ {
		power := 200
		if !free && i == 1 {
			power = -1
		}
		tick(&g, i, power, 100000, dy)
		if g[2].won {
			return float64(i-1) + g[2].finishTime
		}
	}
	return 11
}
func TestWitness(t *testing.T) {
	solo := witness(120, 180, true, 0)
	if math.Abs(solo-(1.+100./1050)) > 1e-10 {
		t.Fatal(solo)
	}
	best, bestY := 11., 0
	for y := 16000; y <= 30000; y++ {
		v := witness(120, 180, false, float64(y))
		if v < best {
			best = v
			bestY = y
		}
	}
	t.Logf("free %.12f  response (100000,%d) time %.12f  delay %.12f", solo, bestY, best, best-solo)
	g := trial(120, 180, false)
	for i := 1; i <= 8; i++ {
		power := 200
		if i == 1 {
			power = -1
		}
		tick(&g, i, power, 100000, float64(bestY))
		p := g[2]
		t.Log(i, p.p.x-8000, p.p.y-4500, p.s.x, p.s.y, p.shieldtimer, contactMask)
	}
	if best < 7.087474 || best > 7.096 {
		t.Fatal(best)
	}
}
func TestBelowSix(t *testing.T) {
	g := trial(120, 180, false)
	for i := 1; i <= 8; i++ {
		dy := 23906.
		if i == 6 {
			dy = 23826
		}
		p := 200
		if i == 1 {
			p = -1
		}
		tick(&g, i, p, 100000, dy)
		b := g[2]
		t.Log("turn", i, b.p.x-8000, b.p.y-4500, b.s.x, b.s.y, contactMask)
		if b.won {
			delay := float64(i-1) + b.finishTime - 1. - 100./1050
			t.Logf("response time %.14f delay %.14f", float64(i-1)+b.finishTime, delay)
			if delay >= 6 || delay < 5.99223 {
				t.Fatal(delay)
			}
			return
		}
	}
	t.Fatal("no finish")
}
func TestAttempts(t *testing.T) {
	rng := rand.New(rand.NewSource(425))
	count := 0
	for h := 118; h <= 122; h++ {
		for k := 176; k <= 184; k++ {
			for j := 0; j < 3000; j++ {
				g := trial(h, k, false)
				for i := 1; i <= 8; i++ {
					p := rng.Intn(201)
					switch rng.Intn(5) {
					case 0:
						p = -1
					case 1:
						p = 0
					case 2:
						p = 200
					}
					if i == 1 && j%3 == 0 {
						p = -1
					}
					dx, dy := float64(rng.Intn(200001)-100000), float64(rng.Intn(200001)-100000)
					if i > 1 && j%2 == 0 {
						p = 200
						dx = 100000
						dy = float64(20000 + rng.Intn(10001))
					}
					tick(&g, i, p, dx, dy)
					if i == 1 {
						if contactMask == 0 {
							t.Fatal("escape")
						}
						if p >= 0 && (g[2].p.x > 8000-1497 || g[2].s.x > -722 || g[0].p.x < 8000-393 || g[0].s.x < 36) {
							t.Fatal("normal", g)
						}
					}
					if i > 1 && i <= 7 && contactMask != 0 {
						t.Fatal("recollision", g)
					}
					if g[2].won {
						if float64(i-1)+g[2].finishTime < 7.06405 {
							t.Fatal("counterexample")
						}
						break
					}
				}
				count++
			}
		}
	}
	t.Log("referee samples", count)
}
func TestStrip(t *testing.T) {
	for h := 118; h <= 122; h++ {
		for k := 176; k <= 184; k++ {
			g := trial(h, k, false)
			for i := 1; i <= 8; i++ {
				dy := 23906.
				if i == 6 {
					dy = 23826
				}
				p := 200
				if i == 1 {
					p = -1
				}
				tick(&g, i, p, 100000, dy)
			}
			if !g[2].won {
				t.Fatal("no finish")
			}
			t.Logf("GRID %d %d %.14f", h, k, 6+g[2].finishTime-100./1050)
		}
	}
}
func TestSharp(t *testing.T) {
	g := trial(120, 180, false)
	for i, dy := range []float64{21280, 21280, 21280, 21280, 21280, 23476, 23942, 23942} {
		p := 200
		if i == 0 {
			p = -1
		}
		tick(&g, i+1, p, 100000, dy)
		b := g[2]
		t.Log("sharp", i+1, b.p.x-8000, b.p.y-4500, b.s.x, b.s.y, contactMask)
	}
	if !g[2].won || math.Abs(g[2].finishTime-0.09461623749266819) > 1e-12 || g[2].p.x != 7942 || g[2].p.y != 4461 {
		t.Fatal("sharp response mismatch")
	}
	t.Logf("time %.15f  delay %.15f", 7+g[2].finishTime, 6+g[2].finishTime-100./1050)
}
