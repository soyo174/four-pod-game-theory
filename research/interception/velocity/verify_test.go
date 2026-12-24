package main

import (
	"encoding/csv"
	"math"
	"os"
	"strconv"
	"testing"
)

func TestAll(t *testing.T) {
	f, err := os.Open("table.csv")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	r, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	globalCp = gameMap{{8000, 4500}}
	globalNumCp = 1
	if len(r) != 46 {
		t.Fatal("size")
	}
	for _, record := range r[1:] {
		z := [13]int{}
		for i := range z {
			z[i], err = strconv.Atoi(record[i])
			if err != nil {
				t.Fatal(err)
			}
		}
		playerTimeout = [2]int{100, 100}
		var g game
		g[0] = object{p: point{7670, 4700}, s: point{float64(z[0]), float64(z[1])}, boosted: 1}
		g[2] = object{p: point{6300, 4500}, s: point{800, 0}, boosted: 1}
		g[1].p = point{38000, 39000}
		g[3].p = point{48000, 49000}
		var x, y, dx, dy int
		for i := 1; i <= 8; i++ {
			var m [4]playerMove
			m[0] = playerMove{target: point{0, 4500}, shield: i == 1}
			pos := g[2].p
			dest := point{pos.x + 1000000, pos.y + float64(z[9+max(i-5, 0)])}
			if math.Abs(dest.x) > 1048575 || math.Abs(dest.y) > 1048575 {
				t.Fatal("target")
			}
			m[2] = playerMove{target: dest, thrust: 200, shield: i == 1}
			if i == 1 {
				m[2].thrust = 0
			}
			contactMask = 0
			applyTurn(&g, m, i-1)
			if (contactMask != 0) != (i == 1) || g[2].won != (i == 8) {
				t.Fatal("event", z, i)
			}
			if i == 8 {
				x = int(pos.x) - 8000
				y = int(pos.y) - 4500
				dx = int(g[2].p.x - pos.x)
				dy = int(g[2].p.y - pos.y)
			}
		}
		if x != z[5] || y != z[6] || dx != z[7] || dy != z[8] || dx*dx+dy*dy != z[2] || 2*(x*dx+y*dy) != z[3] || x*x+y*y-360000 != z[4] {
			t.Errorf("mismatch (%d,%d) got %d %d %d %d want %v", z[0], z[1], x, y, dx, dy, z[5:9])
		}
		delay, err := strconv.ParseFloat(record[16], 64)
		if err != nil || math.Abs(6+g[2].finishTime-2./21-delay) > 1e-11 {
			t.Errorf("value %.12f vs %.12f", 6+g[2].finishTime-2./21, delay)
		}
	}
	if !t.Failed() {
		t.Log("All 45 witnesses reproduce the terminal segment, crossing time and contact pattern.")
	}
}
