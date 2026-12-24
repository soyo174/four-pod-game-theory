package main

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"
)

type Plan struct {
	Actions [][]any
	Targets []float64 `json:"B_targets"`
}

func loadPlan(t *testing.T) map[string]Plan {
	data, e := os.ReadFile("plans.json")
	if e != nil {
		t.Fatal(e)
	}
	var plans map[string]Plan
	if err := json.Unmarshal(data, &plans); err != nil {
		t.Fatal(err)
	}
	return plans
}
func begin(mode string) game {
	globalCp = gameMap{{1000, 1000}, {8000, 4500}}
	globalNumCp = 2
	playerTimeout = [2]int{100, 100}
	var g game
	g[0] = object{p: point{7870, 4500}, angle: math.Pi, boosted: 1}
	g[2] = object{p: point{5500, 4500}, s: point{800, 0}, boosted: 1, next: 1}
	if mode == "approach" {
		g[0].p = point{7875, 5007}
		g[0].angle = 236 * degToRad
		g[2].p = point{4249, 4500}
		g[2].s.x = 1109
		g[2].shieldtimer = 2
	}
	g[1].p = point{35000, 45000}
	g[3].p = point{45000, 45000}
	return g
}
func run(t *testing.T, p Plan, mode, kind string, rng *rand.Rand) (float64, float64) {
	g := begin(mode)
	if mode == "free" && len(p.Targets) == 2 {
		g[0].p.x = p.Targets[0]
		g[0].s.x = p.Targets[1]
	}
	if kind == "freeSolo" {
		g[0].p = point{26000, 26000}
	}
	when := 100.
	finish := 100.
	for i, a := range p.Actions {
		m := [4]playerMove{}
		cmd, ok := parseMove(fmt.Sprint(a[0], " ", a[1], " ", a[2]))
		if !ok {
			t.Fatal(a)
		}
		if kind == "freeSolo" {
			cmd = playerMove{target: g[0].p}
		}
		if kind == "rush" && i == 1 {
			cmd = playerMove{target: point{0, 4500}, thrust: 200}
		}
		m[0] = cmd
		power := 200
		dx, dy := 100000., 0.
		if kind == "slow" || kind == "rush" {
			if i == 0 {
				power = 0
			}
			if i == 1 {
				power = -1
			}
		} else if kind == "witness" {
			if i == 2 {
				power = -1
			}
			dx = 1000000.
			dy = p.Targets[max(i-6, 0)]
		} else if kind == "random" {
			power = rng.Intn(201)
			switch rng.Intn(6) {
			case 0:
				power = 0
			case 1:
				power = 200
			case 2:
				power = -1
			}
			dx = float64(rng.Intn(200001) - 100000)
			dy = float64(rng.Intn(200001) - 100000)
			if i >= 3 && rng.Intn(2) == 0 {
				power = 200
				dx = 100000
				dy = 0
			}
		}
		b := g[2]
		m[2] = playerMove{target: point{b.p.x + dx, b.p.y + dy}, thrust: max(power, 0), shield: power < 0}
		if mode == "approach" && i == 2 && kind != "freeSolo" {
			if g[0].p != (point{7670, 4700}) || g[0].s != (point{-122, -182}) || b.p != (point{6300, 4500}) || b.s != (point{800, 0}) {
				t.Fatal("join state", g)
			}
		}
		// Before first contact, use the referee's steering, acceleration and collision methods on a copy.
		before := g
		contactMask = 0
		applyTurn(&g, m, i)
		if contactMask != 0 && when == 100 {
			for _, j := range []int{0, 2} {
				z := &before[j]
				if z.p != m[j].target {
					z.applyRotate(m[j].target)
					if !m[j].shield && z.shieldtimer == 0 {
						z.applyThrust(m[j].thrust)
					}
				}
			}
			frac := before[2].newCollide(&before[0], 800*800)
			if frac < 0 || frac > 1 {
				t.Fatal("contact", frac)
			}
			when = float64(i) + frac
		}
		if g[2].won {
			finish = float64(i) + g[2].finishTime
		}
		if kind != "random" && kind != "freeSolo" {
			t.Logf("%s %s turn %d A (%.0f %.0f) v (%.0f %.0f) B (%.0f %.0f) v (%.0f %.0f)", mode, kind, i+1, g[0].p.x, g[0].p.y, g[0].s.x, g[0].s.y, g[2].p.x, g[2].p.y, g[2].s.x, g[2].s.y)
		}
		if g[2].won {
			break
		}
	}
	return when, finish
}
func TestPlans(t *testing.T) {
	plans := loadPlan(t)
	for _, mode := range []string{"free", "approach"} {
		p := plans[mode]
		_, solo := run(t, p, mode, "freeSolo", nil)
		if mode == "free" && math.Abs(solo-13./7) > 1e-10 || mode == "approach" && math.Abs(solo-2-23./21) > 1e-10 {
			t.Fatal("solo", solo)
		}
		t.Log(mode, "solo", solo)
		if mode == "free" {
			for _, kind := range []string{"slow", "fast", "rush"} {
				x, f := run(t, p, mode, kind, nil)
				t.Log("result", mode, kind, x, f)
				if kind == "slow" && math.Abs(x-142./85) > 1e-10 || kind == "fast" && math.Abs(x-159./122) > 1e-10 || kind == "rush" && !(x < 142./85 && f < 4) {
					t.Fatal(x, f)
				}
				if kind != "rush" && f < 8 {
					t.Fatal(f)
				}
			}
		} else {
			x, f := run(t, p, mode, "witness", nil)
			if math.Abs(x-2.623314883565854) > 1e-10 || math.Abs(f-solo-6.017399384163933) > 1e-10 {
				t.Fatal(x, f)
			}
			t.Log("result", mode, x, f, f-solo)
		}
	}
}
func TestResponses(t *testing.T) {
	rng := rand.New(rand.NewSource(1267))
	plans := loadPlan(t)
	for _, mode := range []string{"free", "approach"} {
		low, high, limit := 159./122, 142./85, 8.
		if mode == "approach" {
			low, high, limit = 2.5136419409, 2.6233148836, 9.11263747939
		}
		a, b := 100., 0.
		for sample := 0; sample < 100000; sample++ {
			p := plans[mode]
			if mode == "approach" && sample%2 == 1 {
				p.Actions = append([][]any(nil), p.Actions...)
				p.Actions[0] = []any{7814, 4914, 111}
				p.Actions[1] = []any{7721, 4778, 165}
			}
			tau, end := run(t, p, mode, "random", rng)
			if tau < low-1e-9 || tau > high+1e-9 || end < limit-1e-9 {
				t.Fatal(mode, tau, end)
			}
			a = math.Min(a, tau)
			b = math.Max(b, tau)
		}
		t.Log(mode, "sampled", 100000, "contact range", a, b)
	}
}
func TestFamily(t *testing.T) {
	p := loadPlan(t)["free"]
	rng := rand.New(rand.NewSource(606))
	for v := 0; v <= 5; v++ {
		for d := 325; d <= 330; d++ {
			h := (200 - v) * 17 / 20
			low, high := 1+float64(700-d)/float64(1050+h), 1+float64(900-d)/float64(680+h)
			p.Targets = []float64{float64(8200 - v - d), float64(v)}
			for j := 0; j < 500; j++ {
				a, b := run(t, p, "free", "random", rng)
				if a < low-1e-10 || a > high+1e-10 || b < 8 {
					t.Fatal(v, d, a, b)
				}
			}
		}
	}
	t.Log("36 initial states checked, 18000 extra samples")
}
