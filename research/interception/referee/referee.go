package main

import (
	"bufio"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
	"strings"
	"time"
)

// GAME CONSTANTS
const podRSQ = 800 * 800
const cpRSQ = 600 * 600
const podCount = 4
const minImpulse = 120
const frictionVal = 0.85
const checkpointGenerationGap = 30
const drawWinner = 2 // Internal terminal outcome; -1 denotes an unfinished rollout.

var traceContacts bool
var traceTurn int
var contactMask uint8
var effectSeat = -1
var effectContacts uint8
var gatePowerLabels bool
var gateJointLabels map[int][]gateJointCandidate
var transferAudit bool
var transferPairs uint16
var omittedContact int // tag = 4*lower pod + higher pod; zero means normal physics
var effectHistory []effectFrame
var remainingLegs []float64
var endPasses [4]int
var firstHundred struct {
	turns         int
	passed        [4]int
	idle, maxIdle [2]int
}

// MATH CONSTANTS
const fullCircle = (2 * math.Pi)
const radToDeg = 180.0 / math.Pi
const degToRad = math.Pi / 180.0
const maxRotate = (18.0 * degToRad)

//types

type distanceSqType float64
type gameMap []point

type point struct {
	x float64
	y float64
}

type object struct {
	p           point
	s           point
	angle       float64
	unoriented  bool
	next        int
	shieldtimer int
	boosted     int
	won         bool
	finishTime  float64 // Time within the finishing turn, in [0, 1].
}

type playerMove struct {
	target point
	thrust int
	shield bool
	boost  bool
}

type game [podCount]object

var globalCp gameMap
var globalNumCp int
var playerTimeout [2]int

// taken from AGADE CSB RUNNER ARENA
// https://github.com/Agade09/CSB-Runner-Arena/blob/master/Arena.cpp
var possibleMaps = []gameMap{
	{{12460, 1350}, {10540, 5980}, {3580, 5180}, {13580, 7600}},
	{{3600, 5280}, {13840, 5080}, {10680, 2280}, {8700, 7460}, {7200, 2160}},
	{{4560, 2180}, {7350, 4940}, {3320, 7230}, {14580, 7700}, {10560, 5060}, {13100, 2320}},
	{{5010, 5260}, {11480, 6080}, {9100, 1840}}, {{14660, 1410}, {3450, 7220}, {9420, 7240}, {5970, 4240}},
	{{3640, 4420}, {8000, 7900}, {13300, 5540}, {9560, 1400}},
	{{4100, 7420}, {13500, 2340}, {12940, 7220}, {5640, 2580}},
	{{14520, 7780}, {6320, 4290}, {7800, 860}, {7660, 5970}, {3140, 7540}, {9520, 4380}},
	{{10040, 5970}, {13920, 1940}, {8020, 3260}, {2670, 7020}}, {{7500, 6940}, {6000, 5360}, {11300, 2820}},
	{{4060, 4660}, {13040, 1900}, {6560, 7840}, {7480, 1360}, {12700, 7100}},
	{{3020, 5190}, {6280, 7760}, {14100, 7760}, {13880, 1220}, {10240, 4920}, {6100, 2200}},
	{{10323, 3366}, {11203, 5425}, {7259, 6656}, {5425, 2838}}}

const javaRandomMultiplier = 0x5DEECE66D
const javaRandomMask = (1 << 48) - 1

// javaRandom reproduces java.util.Random's bounded draws for official maps.
type javaRandom uint64

func (rng *javaRandom) nextInt(bound int64) int {
	for {
		*rng = (*rng*javaRandomMultiplier + 0xB) & javaRandomMask
		bits := int64(*rng >> 17)
		if bound&(bound-1) == 0 {
			return int((bound * bits) >> 31)
		}
		value := bits % bound
		if bits-value+bound-1 < 1<<31 {
			return int(value)
		}
	}
}

func generateMap(seed int64, legacy bool) gameMap {
	if legacy {
		return generateLegacyMap(seed)
	}
	rng := javaRandom(seed^javaRandomMultiplier) & javaRandomMask
	base := possibleMaps[rng.nextInt(int64(len(possibleMaps)))]
	rotation := rng.nextInt(int64(len(base)))
	track := make(gameMap, len(base))
	for i := range track {
		p := base[(i+len(base)-rotation)%len(base)]
		p.x += float64(rng.nextInt(checkpointGenerationGap*2+1) - checkpointGenerationGap)
		p.y += float64(rng.nextInt(checkpointGenerationGap*2-1) - checkpointGenerationGap)
		track[i] = p
	}
	return track
}

// generateLegacyMap keeps seed-only local arenas reproducible.
func generateLegacyMap(seed int64) gameMap {
	rng := rand.New(rand.NewSource(seed))
	track := append(gameMap(nil), possibleMaps[rng.Intn(len(possibleMaps))]...)
	for i, p := range track {
		track[i].x = p.x + float64(rng.Intn(checkpointGenerationGap*2+1)-checkpointGenerationGap)
		track[i].y = p.y + float64(rng.Intn(checkpointGenerationGap*2+1)-checkpointGenerationGap)
	}
	for i := len(track) - 1; i > 0; i-- {
		j := rng.Intn(i)
		track[j], track[i] = track[i], track[j]
	}
	return track
}

func (p *point) dot(n point) float64 {
	return p.x*n.x + p.y*n.y
}

func (p *point) norm() float64 {
	return (math.Sqrt(((p.x * p.x) + (p.y * p.y))))
}

func (g *game) nextTurn() {
	t := 1.0
	segmentStart := 0.0
	curps := [4]point{g[0].p, g[1].p, g[2].p, g[3].p}
	for t > 0.0 {
		first := t
		cli := 0
		clj := 0
		for i := podCount - 1; i > 0; i-- {
			for j := i - 1; j >= 0; j-- {
				if 4*j+i == omittedContact {
					continue
				}
				tx := g[i].newCollide(&g[j], podRSQ)
				if tx <= first {
					first = tx
					cli = i
					clj = j
				}
			}
		}

		g.forwardTime(first)
		t -= first
		if cli != clj {
			g.bounce(cli, clj)

		}
		if t > 0 {
			segmentEnd := 1 - t
			for i := 0; i < podCount; i++ {
				g[i].checkCheckpoint(i, curps[i], segmentStart, segmentEnd)
			}
			segmentStart = segmentEnd
			curps = [4]point{g[0].p, g[1].p, g[2].p, g[3].p}
		}
	}
	for i := 0; i < podCount; i++ {
		g[i].endTurn(i)
		g[i].checkCheckpoint(i, curps[i], segmentStart, 1)
	}
	playerTimeout[0]--
	playerTimeout[1]--

}

const EPSILON = .00001

func (g *game) bounce(p1 int, p2 int) {
	if effectSeat >= 0 {
		effectContacts |= 1<<p1 | 1<<p2
		if transferAudit {
			transferPairs |= 1 << (4*p2 + p1) // nextTurn visits p1 > p2
		}
	}
	if p1/2 != p2/2 {
		contactMask |= 1<<p1 | 1<<p2
	}

	oa := &g[p1]
	ob := &g[p2]
	beforeA, beforeB := oa.s, ob.s

	normal := ob.p
	normal.x -= oa.p.x
	normal.y -= oa.p.y
	dd := normal.norm()
	normal.x /= dd
	normal.y /= dd

	relv := oa.s
	relv.x -= ob.s.x
	relv.y -= ob.s.y

	var m1 float64 = 1
	var m2 float64 = 1
	if oa.shieldtimer == 4 {
		m1 = 0.1
	}
	if ob.shieldtimer == 4 {
		m2 = 0.1
	}
	force := normal.dot(relv) / (m1 + m2)
	if force < 120 {
		force += 120
	} else {
		force += force
	}
	impulse := normal
	impulse.x *= -force
	impulse.y *= -force
	oa.s.x += impulse.x * m1
	oa.s.y += impulse.y * m1
	ob.s.x += -impulse.x * m2
	ob.s.y += -impulse.y * m2
	if traceContacts {
		fmt.Fprintf(os.Stderr, "contact %d %d %d %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n",
			traceTurn, p1, p2, oa.p.x, oa.p.y, ob.p.x, ob.p.y, beforeA.x, beforeA.y, beforeB.x, beforeB.y,
			oa.s.x, oa.s.y, ob.s.x, ob.s.y)
	}
	if dd <= 800 {
		dd -= 800
		oa.p.x += (normal.x * -(-dd/2 + EPSILON))
		oa.p.y += (normal.y * -(-dd/2 + EPSILON))
		ob.p.x += (normal.x * (-dd/2 + EPSILON))
		ob.p.y += (normal.y * (-dd/2 + EPSILON))
	}
}

func getAngle(start point, end point) float64 {

	dx := (end.x - start.x)
	dy := (end.y - start.y)
	a := (math.Atan2(dy, dx))
	return a
}

func distance2(p1 point, p2 point) distanceSqType {
	x := distanceSqType(p2.x - p1.x)
	x = x * x
	y := distanceSqType(p2.y - p1.y)
	y = y * y
	return x + y
}

func distance(p1 point, p2 point) float64 {
	return (math.Sqrt(float64(distance2(p1, p2))))
}

func (obj *object) passCheckpoint(podn int) {
	if traceContacts && effectSeat >= 0 {
		fmt.Fprintf(os.Stderr, "gate %d %d %d\n", traceTurn, podn, obj.next)
	}

	obj.next = (obj.next + 1)
	if obj.next >= globalNumCp {
		obj.next = globalNumCp - 1
		obj.won = true
	}
	if podn < 2 {
		playerTimeout[0] = 102
	} else {
		playerTimeout[1] = 102
	}
}

func (obj *object) checkCheckpoint(pod int, from point, start, end float64) {
	cp := globalCp[obj.next]
	if obj.won || cpCollide(from, obj.p, cp, cpRSQ) == 0 {
		return
	}
	if obj.next == globalNumCp-1 {
		obj.finishTime = start
		cx, cy := cp.x-from.x, cp.y-from.y
		outside := cx*cx + cy*cy - cpRSQ
		if outside > 0 {
			dx, dy := obj.p.x-from.x, obj.p.y-from.y
			along := cx*dx + cy*dy
			disc := along*along - (dx*dx+dy*dy)*outside
			// Smaller segment/circle root, rationalized to avoid cancellation.
			entry := outside / (along + math.Sqrt(math.Max(0, disc)))
			obj.finishTime += (end - start) * math.Min(entry, 1)
		}
	}
	obj.passCheckpoint(pod)
}

func (g *game) forwardTime(t float64) {
	for i := 0; i < podCount; i++ {
		obj := &g[i]
		obj.p.x += (obj.s.x * (t))
		obj.p.y += (obj.s.y * (t))
	}
}

func round(x float64) float64 {

	x = (math.Floor((x) + 0.50000))
	return x
}
func (obj *object) newCollide(b *object, rsq float64) float64 {

	p := point{b.p.x - obj.p.x, b.p.y - obj.p.y}
	pLength2 := p.x*p.x + p.y*p.y

	if pLength2 <= rsq {
		return 0
	}

	v := point{(b.s.x - obj.s.x), (b.s.y - obj.s.y)}
	dot := p.dot(v)

	if dot > 0 {
		return 10
	}

	vLength2 := v.x*v.x + v.y*v.y
	if vLength2 == 0 {
		return 10
	}
	disc := dot*dot - vLength2*(pLength2-rsq)

	if disc < 0 {
		return 10
	}

	discdist := (math.Sqrt(disc))
	t1 := (-dot - discdist) / vLength2
	return float64(t1)
}

func cpCollide(p1 point, p2 point, cp point, cpRSQ float64) byte {
	dx, dy := p2.x-p1.x, p2.y-p1.y
	cx, cy := cp.x-p1.x, cp.y-p1.y
	lengthSq := dx*dx + dy*dy
	along := cx*dx + cy*dy
	switch {
	case along <= 0:
		if cx*cx+cy*cy < cpRSQ {
			return 1
		}
	case along >= lengthSq:
		ex, ey := cp.x-p2.x, cp.y-p2.y
		d2 := ex*ex + ey*ey
		// Entry at t=1 counts. Exact tangency, including at t=1, does not.
		if d2 < cpRSQ || (d2 == cpRSQ && along > lengthSq) {
			return 1
		}
	default:
		cross := cx*dy - cy*dx
		if cross*cross < cpRSQ*lengthSq {
			return 1
		}
	}
	return 0
}

func (obj *object) applyRotate(p point) {

	a := getAngle(obj.p, p)

	rotateAngle := obj.diffAngle(p)
	if rotateAngle < -maxRotate {
		a = obj.angle - maxRotate
	}
	if rotateAngle > maxRotate {
		a = obj.angle + maxRotate
	}
	obj.angle = a
	/*for obj.angle < 0 {
		obj.angle += fullCircle
	}
	for obj.angle > fullCircle {
		obj.angle -= fullCircle
	}*/
}

func (obj *object) applyThrust(t int) {
	cs, cc := math.Sincos(obj.angle)
	obj.s.x += (cc * float64(t))
	obj.s.y += (cs * float64(t))
}

func (obj *object) endTurn(podn int) {
	if obj.s.x > 0 {
		obj.s.x = (math.Trunc((obj.s.x * frictionVal)))
	} else {
		obj.s.x = (math.Trunc((obj.s.x * frictionVal)))
	}
	if obj.s.y > 0 {
		obj.s.y = (math.Trunc((obj.s.y * frictionVal)))
	} else {
		obj.s.y = (math.Trunc((obj.s.y * frictionVal)))
	}

	obj.p.x = round(obj.p.x)
	obj.p.y = round(obj.p.y)

	if obj.shieldtimer > 0 {
		obj.shieldtimer--
	}
}

func (obj *object) diffAngle(p point) float64 {

	a := getAngle(obj.p, p)
	da := math.Mod(a-obj.angle, math.Pi*2)
	return math.Mod(2*da, math.Pi*2) - da
}

func testMode() {

	scanner := bufio.NewScanner(os.Stdin)
	track, err := readMap(scanner)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	globalCp, globalNumCp = track, len(track)
	var nTest int
	scanner.Scan()
	fmt.Sscan(scanner.Text(), &nTest)
	var g game
	initialiseGame(&g, track)
	for tn := 0; tn < nTest; tn++ {
		for i := 0; i < podCount; i++ {
			scanner.Scan()
		}
		var moves [podCount]playerMove
		for i := range moves {
			if !scanner.Scan() {
				fmt.Fprintln(os.Stderr, "missing test action")
				os.Exit(1)
			}
			move, ok := parseMove(scanner.Text())
			if !ok {
				fmt.Fprintln(os.Stderr, "invalid test action")
				os.Exit(1)
			}
			moves[i] = move
		}
		applyTurn(&g, moves, tn)
		for i := 0; i < podCount; i++ {
			p := &g[i]
			fmt.Printf("%d %d %d %d %f %d %d %d\n", int(p.p.x), int(p.p.y), int(p.s.x), int(p.s.y), p.angle*radToDeg, p.next, p.shieldtimer, p.boosted)
		}
	}
}

var startPointMult = [4]point{{500, -500}, {-500, 500}, {1500, -1500}, {-1500, 1500}}

func readMap(scanner *bufio.Scanner) (gameMap, error) {
	if !scanner.Scan() {
		return nil, fmt.Errorf("missing checkpoint count")
	}
	count, err := strconv.Atoi(strings.TrimSpace(scanner.Text()))
	if err != nil || count < 2 {
		return nil, fmt.Errorf("expected at least two checkpoints")
	}
	var track gameMap
	for i := 0; i < count; i++ {
		if !scanner.Scan() {
			return nil, fmt.Errorf("missing checkpoint %d", i)
		}
		fields := strings.Fields(scanner.Text())
		if len(fields) != 2 {
			return nil, fmt.Errorf("expected two coordinates for checkpoint %d", i)
		}
		x, errX := strconv.ParseInt(fields[0], 10, 32)
		y, errY := strconv.ParseInt(fields[1], 10, 32)
		if errX != nil || errY != nil {
			return nil, fmt.Errorf("invalid coordinates for checkpoint %d", i)
		}
		track = append(track, point{float64(x), float64(y)})
	}
	if track[0] == track[1] {
		return nil, fmt.Errorf("the starting grid requires distinct first and second checkpoints")
	}
	return track, nil
}

func initialiseGame(g *game, m gameMap) {
	cp1minus0 := point{}
	cp1minus0.x = m[1].x - m[0].x
	cp1minus0.y = m[1].y - m[0].y
	dd := distance(m[1], m[0])
	cp1minus0.x /= dd
	cp1minus0.y /= dd

	for podN := range g {
		p := &g[podN]
		p.angle = -1 * degToRad
		p.unoriented = true
		p.next = 1
		p.p.x = round(m[0].x + cp1minus0.y*startPointMult[podN].x)
		p.p.y = round(m[0].y + cp1minus0.x*startPointMult[podN].y)
	}
}

func main() {
	validateMode := false
	auditSeat := -1
	shieldSeat := -1
	legacyMaps, mapSizes := false, false
	for _, arg := range os.Args[1:] {
		switch arg {
		case "-legacy-maps":
			legacyMaps = true
		case "-map-sizes":
			mapSizes = true
		}
	}
	if mapSizes {
		in := bufio.NewReader(os.Stdin)
		var seed int64
		for {
			if _, err := fmt.Fscan(in, &seed); err != nil {
				return
			}
			fmt.Println(len(generateMap(seed, legacyMaps)))
		}
	}
	if len(os.Args) == 2 && os.Args[1] == "-shield0" {
		shieldSeat = 0
	}
	if len(os.Args) == 2 && os.Args[1] == "-shield1" {
		shieldSeat = 1
	}
	if len(os.Args) == 2 && os.Args[1] == "-audit0" {
		auditSeat = 0
	}
	if len(os.Args) == 2 && os.Args[1] == "-audit1" {
		auditSeat = 1
	}
	if len(os.Args) > 1 {
		if os.Args[1] == "-transfers0" || os.Args[1] == "-transfers1" {
			effectSeat = int(os.Args[1][len("-transfers")] - '0')
			transferAudit = true
			fmt.Fprintln(os.Stderr, "transfers-v1")
			fmt.Fprintln(os.Stderr, "effects-v1")
		}
		if os.Args[1] == "-effects0" || os.Args[1] == "-effects1" {
			effectSeat = int(os.Args[1][len("-effects")] - '0')
			fmt.Fprintln(os.Stderr, "effects-v1")
		}
		if os.Args[1] == "-gate-powers0" || os.Args[1] == "-gate-powers1" {
			effectSeat = int(os.Args[1][len("-gate-powers")] - '0')
			gatePowerLabels = true
			fmt.Fprintln(os.Stderr, "gate-powers-v1")
		}
		if os.Args[1] == "-gate-joints0" || os.Args[1] == "-gate-joints1" {
			if len(os.Args) != 3 {
				fmt.Fprintln(os.Stderr, "gate joint labels require a candidate file")
				os.Exit(2)
			}
			effectSeat = int(os.Args[1][len("-gate-joints")] - '0')
			var err error
			gateJointLabels, err = readGateJointCandidates(os.Args[2])
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(2)
			}
			fmt.Fprintln(os.Stderr, "gate-joints-v1")
		}
		if os.Args[1] == "-test" {
			testMode()
			return
		}
	}
	playerTimeout[0] = 100
	playerTimeout[1] = 100
	seed := time.Now().UTC().UnixNano()
	scanner := bufio.NewScanner(os.Stdin)
	started := false
	var players int
	paceSeat, paceTurns := -1, 0

	for started == false {
		if !scanner.Scan() {
			return
		}
		startText := strings.Fields(scanner.Text())
		if len(startText) == 0 {
			continue
		}
		if (startText[0] == "###Start" || startText[0] == "###Seed") && len(startText) != 2 {
			fmt.Fprintln(os.Stderr, "expected one argument for", startText[0])
			os.Exit(1)
		}
		if startText[0] == "###Start" {
			var err error
			players, err = strconv.Atoi(startText[1])
			if err != nil || players != 2 {
				fmt.Fprintln(os.Stderr, "Error with player count input")
				os.Exit(-1)
			}
			started = true
		} else if startText[0] == "###Seed" {
			v, err := strconv.ParseInt(startText[1], 10, 64)
			fmt.Fprintln(os.Stderr, v)
			if err == nil {
				seed = v
			}
		} else if startText[0] == "###PaceRace" {
			if _, err := fmt.Sscanf(scanner.Text(), "###PaceRace %d %d", &paceSeat, &paceTurns); err != nil ||
				paceSeat < 0 || paceSeat > 1 || paceTurns < 1 || paceTurns > 500 {
				fmt.Fprintln(os.Stderr, "invalid pace benchmark")
				os.Exit(1)
			}
		} else if startText[0] == "###Validate" {
			validateMode = true
			players = 2
			started = true
		} else {
			fmt.Fprintln(os.Stderr, "Unsupported startup command: ", startText[0])
			os.Exit(0)
		}
	}
	var currentMap gameMap
	if validateMode {
		var err error
		currentMap, err = readMap(scanner)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	} else {
		currentMap = generateMap(seed, legacyMaps)
	}
	//setup global checkpoints
	laps := 3
	for i := 0; i < laps; i++ {
		globalCp = append(globalCp, currentMap...)
	}
	//add last checkpoint at the end
	globalCp = append(globalCp, currentMap[0])
	globalNumCp = len(globalCp)
	remainingLegs = make([]float64, globalNumCp)
	for i := globalNumCp - 2; i >= 0; i-- {
		remainingLegs[i] = remainingLegs[i+1] + distance(globalCp[i], globalCp[i+1])
	}
	var g game
	initialiseGame(&g, currentMap)
	outputSetup(currentMap, 2, laps)
	for turnCount := 0; turnCount < 500; turnCount++ {
		traceTurn = turnCount
		traceContacts = validateMode && (effectSeat >= 0 && !gatePowerLabels && gateJointLabels == nil ||
			len(os.Args) == 2 && os.Args[1] == "-contacts")
		var moves [4]playerMove
		for player := 0; player < players; player++ {
			givePlayerOutput(&g, player, currentMap)

			theseMoves, valid := getPlayerInput(player, scanner)
			if valid == false {
				fmt.Fprintln(os.Stderr, "INVALID INPUT", theseMoves)
				endGame(1-player, "invalid_action")
			}
			for i, v := range theseMoves {
				moves[player*2+i] = v
			}

		}

		if validateMode && auditSeat >= 0 {
			auditOptions(g, moves, turnCount, auditSeat)
		}
		if validateMode && shieldSeat >= 0 {
			auditShield(g, moves, turnCount, shieldSeat)
		}
		if validateMode && effectSeat >= 0 {
			effectHistory = append(effectHistory, effectFrame{before: g, timers: playerTimeout, moves: moves})
			effectContacts = 0
			transferPairs = 0
		}
		applyTurn(&g, moves, turnCount)
		if validateMode && effectSeat >= 0 {
			frame := &effectHistory[turnCount]
			frame.contacts, frame.after, frame.afterTimers = effectContacts, g, playerTimeout
			frame.pairs = transferPairs
		}
		for i, pod := range g {
			endPasses[i] = pod.next - 1
			if pod.won {
				endPasses[i]++
			}
		}
		if turnCount < 100 {
			firstHundred.turns = turnCount + 1
			var progressed [2]bool
			for i := range g {
				passed := endPasses[i]
				if passed > firstHundred.passed[i] {
					progressed[i/2] = true
				}
				firstHundred.passed[i] = passed
			}
			for team := 0; team < 2; team++ {
				if progressed[team] {
					firstHundred.idle[team] = 0
				} else {
					firstHundred.idle[team]++
				}
				if firstHundred.idle[team] > firstHundred.maxIdle[team] {
					firstHundred.maxIdle[team] = firstHundred.idle[team]
				}
			}
		}

		if winner := checkpointTimeoutWinner(playerTimeout, paceSeat); winner >= 0 {
			endGame(winner, "checkpoint_timeout")
		}
		if winner := finishWinner(g, paceSeat); winner >= 0 {
			if paceSeat >= 0 && turnCount+1 == paceTurns {
				endGame(drawWinner, "pace_tie")
			}
			endGame(winner, "finish")
		}
		if paceSeat >= 0 && turnCount+1 >= paceTurns {
			endGame(paceSeat, "pace_finish")
		}
	}
	endGame(turnLimitWinner(g), "turn_limit")
}

func checkpointTimeoutWinner(timers [2]int, exemptSeat int) int {
	expired0 := timers[0] <= 0 && exemptSeat != 0
	expired1 := timers[1] <= 0 && exemptSeat != 1
	switch {
	case expired0 && expired1:
		return drawWinner
	case expired0:
		return 1
	case expired1:
		return 0
	default:
		return -1
	}
}

func finishWinner(g game, exemptSeat int) int {
	first := [2]float64{math.Inf(1), math.Inf(1)}
	for i, p := range g {
		seat := i / 2
		if p.won && seat != exemptSeat && p.finishTime < first[seat] {
			first[seat] = p.finishTime
		}
	}
	switch {
	case first[0] < first[1]:
		return 0
	case first[1] < first[0]:
		return 1
	case math.IsInf(first[0], 1):
		return -1
	default:
		return drawWinner
	}
}

func turnLimitWinner(g game) int {
	bestGate := -1
	bestDist := distanceSqType(math.Inf(1))
	winner := -1
	for i, p := range g {
		d := distance2(p.p, globalCp[p.next])
		if p.next > bestGate || (p.next == bestGate && d < bestDist) {
			bestGate, bestDist, winner = p.next, d, i/2
		} else if p.next == bestGate && d == bestDist && winner != i/2 {
			winner = drawWinner
		}
	}
	return winner
}

// Compare the recorded shield with the obsolete distance filter at that instant.
// Both copies start from the same full referee state and the same other commands.
func auditShield(g game, moves [4]playerMove, turn, seat int) {
	for id := 2 * (1 - seat); id < 2*(1-seat)+2; id++ {
		if g[id].shieldtimer == 0 || !moves[id].shield {
			continue
		}
		near := false
		for j := range g {
			if j != id && distance(g[id].p, g[j].p) < 1050 {
				near = true
			}
		}
		if near {
			continue
		}
		savedTimer, savedMask := playerTimeout, contactMask
		control, filtered := g, g
		applyTurn(&control, moves, turn)
		playerTimeout, contactMask = savedTimer, savedMask
		alternative := moves
		alternative[id].shield = false
		alternative[id].thrust = 0
		applyTurn(&filtered, alternative, turn)
		playerTimeout, contactMask = savedTimer, savedMask
		velocity, position := 0.0, 0.0
		for j := 2 * seat; j < 2*seat+2; j++ {
			velocity = math.Max(velocity, distance(control[j].s, filtered[j].s))
			position = math.Max(position, distance(control[j].p, filtered[j].p))
		}
		fmt.Fprintf(os.Stderr, "shield %d %d %.2f %.2f\n", turn, id, velocity, position)
	}
}

func applyTurn(g *game, moves [4]playerMove, _ int) {
	for podN := range g {

		pod := &g[podN]
		move := &moves[podN]
		if move.boost {
			if pod.boosted == 0 {
				pod.boosted = 1
				move.thrust = 650
			} else {
				move.thrust = 200
			}
		}
		if move.shield {
			pod.shieldtimer = 4
		}
		if pod.shieldtimer > 0 {
			move.thrust = 0
		}
		if move.target == pod.p {
			continue
		}
		if pod.unoriented {
			pod.angle = getAngle(pod.p, move.target)
			pod.unoriented = false
		} else {
			pod.applyRotate(move.target)
		}
		pod.applyThrust(moves[podN].thrust)
	}
	g.nextTurn()
}

// Distance-equivalent diagnostic of a team's position after one alternative
// action, including speed toward/ across the gate, rotation, lock and reserves.
func oneTurnValue(g game, seat int) float64 {
	var score [2]float64
	for local := 0; local < 2; local++ {
		p := g[2*seat+local]
		if p.won {
			return 1e7
		}
		to := point{globalCp[p.next].x - p.p.x, globalCp[p.next].y - p.p.y}
		d := math.Max(1, to.norm())
		along := (p.s.x*to.x + p.s.y*to.y) / d
		across := math.Abs(p.s.x*to.y-p.s.y*to.x) / d
		facing := (math.Cos(p.angle)*to.x + math.Sin(p.angle)*to.y) / d
		score[local] = -remainingLegs[p.next] - d + 2*along - 0.25*across + 130*facing -
			160*float64(p.shieldtimer) - 120*float64(p.boosted)
	}
	best := math.Max(score[0], score[1])
	value := best - 0.10*math.Min(6000, math.Abs(score[0]-score[1]))
	if playerTimeout[seat] <= 0 {
		value -= 1e6
	}
	return value
}

// Retrospective only: hold the other three submitted commands fixed. Score
// whether choosing contact was preferable to the best tested avoidance action.
func auditOptions(g game, actual [4]playerMove, turn, seat int) {
	near := false
	for i := 0; i < 2; i++ {
		for j := 2; j < 4; j++ {
			if distance(g[i].p, g[j].p) <= 2100+distance(g[i].s, g[j].s) {
				near = true
			}
		}
	}
	if !near {
		return
	}
	savedTimeout := playerTimeout
	trial := func(cmds [4]playerMove) (float64, uint8) {
		world := g
		playerTimeout = savedTimeout
		contactMask = 0
		applyTurn(&world, cmds, turn)
		value := oneTurnValue(world, seat) - oneTurnValue(world, 1-seat)
		return value, contactMask
	}
	original, contacts := trial(actual)
	bestHit, bestClear := math.Inf(-1), math.Inf(-1)
	record := func(value float64, mask uint8) {
		if mask != 0 {
			bestHit = math.Max(bestHit, value)
		} else {
			bestClear = math.Max(bestClear, value)
		}
	}
	record(original, contacts)
	for i := 2 * seat; i < 2*seat+2; i++ {
		p := g[i]
		base := p.angle
		if turn == 0 {
			base = getAngle(p.p, globalCp[p.next])
		}
		for _, rot := range []float64{-maxRotate, 0, maxRotate} {
			angle := base + rot
			target := point{round(p.p.x + 100000*math.Cos(angle)), round(p.p.y + 100000*math.Sin(angle))}
			for _, power := range []int{0, 100, 200, -1, 650} {
				if power == 650 && (p.boosted != 0 || p.shieldtimer > 0) {
					continue
				}
				moves := actual
				moves[i] = playerMove{target: target, thrust: power, shield: power == -1, boost: power == 650}
				record(trial(moves))
			}
		}
	}
	playerTimeout = savedTimeout
	contactMask = 0
	// Only comparable turns have both a reachable collision and a clear option.
	if !math.IsInf(bestHit, -1) && !math.IsInf(bestClear, -1) {
		fmt.Fprintf(os.Stderr, "choice %d %d %.3f %.3f %.3f\n", turn, contacts, original, bestHit, bestClear)
	}
}

type effectFrame struct {
	pairs               uint16
	before, after       game
	timers, afterTimers [2]int
	moves               [4]playerMove
	contacts            uint8
}

func teamPasses(g game, team int) int {
	best := 0
	for _, p := range g[2*team : 2*team+2] {
		n := p.next - 1
		if p.won {
			n++
		}
		if n > best {
			best = n
		}
	}
	return best
}

// A legal one-command intervention. Subsequent absolute targets and powers are
// held at their recorded values in both worlds, for at most 16 turns.
func gateEffect(t, id, power, h int, verify bool, omitPair int) (times [2]int, winner int) {
	first := effectHistory[t].moves
	if !verify && id >= 0 {
		first[id] = withGatePower(first[id], power)
	}
	out := gateRollout(t, h, verify, omitPair, first)
	return out.times, out.winner
}

type gateOutcome struct {
	times, gained [2]int
	winner        int
}

func withGatePower(move playerMove, power int) playerMove {
	return playerMove{target: move.target, thrust: power, shield: power == -1, boost: power == 650}
}

func gateRollout(t, h int, verify bool, omitPair int, first [4]playerMove) (out gateOutcome) {
	start := effectHistory[t]
	world := start.before
	playerTimeout = start.timers
	defer func() { omittedContact = 0 }()
	out.times = [2]int{h + 1, h + 1}
	out.winner = -1
	startPasses := [2]int{teamPasses(start.before, 0), teamPasses(start.before, 1)}
	for k := 0; k < h; k++ {
		frame := effectHistory[t+k]
		moves := frame.moves
		if k == 0 {
			moves = first
		}
		// Omit this pair for the event turn. If their bodies would still overlap
		// next turn, let them separate before restoring normal collisions.
		if omitPair != 0 && k > 0 && distance2(world[omitPair/4].p, world[omitPair%4].p) > podRSQ {
			omitPair = 0
		}
		omittedContact = omitPair
		applyTurn(&world, moves, t+k)
		if verify && (world != frame.after || playerTimeout != frame.afterTimers) {
			panic("unaltered event continuation differs from the recorded referee state")
		}
		for side := 0; side < 2; side++ {
			out.gained[side] = teamPasses(world, side) - startPasses[side]
			if out.times[side] > h && out.gained[side] > 0 {
				out.times[side] = k + 1
			}
		}
		out.winner = checkpointTimeoutWinner(playerTimeout, -1)
		if out.winner < 0 {
			out.winner = finishWinner(world, -1)
		}
		if out.winner < 0 && t+k+1 == 500 {
			out.winner = turnLimitWinner(world)
		}
		if out.winner >= 0 {
			break
		}
	}
	return
}

type gateJointCandidate struct {
	id    string
	moves [2]playerMove
}

func readGateJointCandidates(path string) (map[int][]gateJointCandidate, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	rows := make(map[int][]gateJointCandidate)
	seen := make(map[string]bool)
	scanner := bufio.NewScanner(file)
	for line := 1; scanner.Scan(); line++ {
		fields := strings.Fields(scanner.Text())
		if len(fields) == 0 {
			continue
		}
		if len(fields) != 8 || fields[1] == "actual" {
			return nil, fmt.Errorf("%s:%d: need turn candidateId x0 y0 power0 x1 y1 power1", path, line)
		}
		turn, err := strconv.Atoi(fields[0])
		key := fmt.Sprintf("%d/%s", turn, fields[1])
		if err != nil || turn < 0 || turn >= 500 || seen[key] {
			return nil, fmt.Errorf("%s:%d: invalid turn or duplicate candidate", path, line)
		}
		seen[key] = true
		candidate := gateJointCandidate{id: fields[1]}
		for pod := 0; pod < 2; pod++ {
			index := 2 + 3*pod
			x, xErr := strconv.ParseFloat(fields[index], 64)
			y, yErr := strconv.ParseFloat(fields[index+1], 64)
			powerText := fields[index+2]
			switch powerText {
			case "SHIELD":
				powerText = "-1"
			case "BOOST":
				powerText = "650"
			}
			power, powerErr := strconv.Atoi(powerText)
			if xErr != nil || yErr != nil || math.IsNaN(x) || math.IsNaN(y) ||
				math.IsInf(x, 0) || math.IsInf(y, 0) || powerErr != nil ||
				(power != -1 && power != 650 && (power < 0 || power > 200)) {
				return nil, fmt.Errorf("%s:%d: invalid target or power", path, line)
			}
			candidate.moves[pod] = withGatePower(playerMove{target: point{x, y}}, power)
		}
		rows[turn] = append(rows[turn], candidate)
	}
	return rows, scanner.Err()
}

func relativeGateWinner(winner, seat int) int {
	if winner < 0 || winner == drawWinner {
		return winner
	}
	if winner == seat {
		return 0
	}
	return 1
}

func gateHorizon(turn int) int {
	return min(16, len(effectHistory)-turn)
}

func writeGateJointLabels(seat int) {
	for turn := range gateJointLabels {
		if turn >= len(effectHistory) {
			fmt.Fprintf(os.Stderr, "gate joint turn %d is outside the factual replay\n", turn)
			os.Exit(2)
		}
	}
	for turn, frame := range effectHistory {
		candidates := gateJointLabels[turn]
		if len(candidates) == 0 {
			continue
		}
		h := gateHorizon(turn)
		write := func(id string, outcome gateOutcome) {
			fmt.Fprintf(os.Stderr, "gate_joint %d %s %d %d %d %d %d %d\n", turn, id, h,
				outcome.times[seat], outcome.times[1-seat], relativeGateWinner(outcome.winner, seat),
				outcome.gained[seat], outcome.gained[1-seat])
		}
		write("actual", gateRollout(turn, h, true, 0, frame.moves))
		for _, candidate := range candidates {
			moves := frame.moves
			copy(moves[2*seat:2*seat+2], candidate.moves[:])
			write(candidate.id, gateRollout(turn, h, false, 0, moves))
		}
	}
}

func gateRaceLeader(world game, seat int) int {
	a, b := 2*seat, 2*seat+1
	first, second := world[a], world[b]
	if second.next > first.next || second.next == first.next &&
		distance2(second.p, globalCp[second.next]) < distance2(first.p, globalCp[first.next]) {
		return b
	}
	return a
}

func writeGatePowerLabels(seat int) {
	near, covered := 0, 0
	for t, frame := range effectHistory {
		world := frame.before
		id := gateRaceLeader(world, seat)
		pod := world[id]
		gate := globalCp[pod.next]
		if distance2(pod.p, gate) > 2600*2600 {
			continue
		}
		near++
		guard := gateRaceLeader(world, 1-seat) ^ 1
		if distance2(world[guard].p, gate) > 1600*1600 {
			continue
		}
		covered++
		h, original := gateHorizon(t), frame.moves[id].thrust
		if frame.moves[id].shield {
			original = -1
		} else if frame.moves[id].boost {
			original = 650
		}
		boost := pod.boosted == 0 && pod.shieldtimer == 0
		write := func(power int, outcome gateOutcome) {
			fmt.Fprintf(os.Stderr, "gate_power %d %d %d %d %t %d %d %d %d %d %d %d\n",
				t, id, h, original, boost, frame.contacts, power,
				outcome.times[seat], outcome.times[1-seat], relativeGateWinner(outcome.winner, seat),
				outcome.gained[seat], outcome.gained[1-seat])
		}
		write(original, gateRollout(t, h, true, 0, frame.moves))
		for _, power := range []int{0, 200, -1, 650} {
			if power == original || power == 650 && !boost {
				continue
			}
			moves := frame.moves
			moves[id] = withGatePower(moves[id], power)
			write(power, gateRollout(t, h, false, 0, moves))
		}
	}
	fmt.Fprintf(os.Stderr, "gate_power_counts %d %d %d\n", len(effectHistory), near, covered)
}

func writeGateEffects(seat int) {
	// All traces above this point belong to the factual race only.
	traceContacts = false
	effectSeat = -1
	savedTimers, savedMask := playerTimeout, contactMask
	for t, frame := range effectHistory {
		h := len(effectHistory) - t
		if h > 16 {
			h = 16
		}
		actual, win := gateEffect(t, -1, 0, h, true, 0)
		if transferAudit {
			for a := 0; a < podCount; a++ {
				for b := a + 1; b < podCount; b++ {
					tag := 4*a + b
					if frame.pairs&(1<<tag) == 0 {
						continue
					}
					alt, altWin := gateEffect(t, -1, 0, h, false, tag)
					fmt.Fprintf(os.Stderr, "transfer %d %d %d %d %d %d %d %d %d %d\n",
						t, a, b, h, actual[seat], actual[1-seat], alt[seat], alt[1-seat], win, altWin)
				}
			}
		}
		for id := 2 * seat; id < 2*seat+2; id++ {
			move, p := frame.moves[id], frame.before[id]
			if (frame.contacts&(1<<id)) == 0 && !move.boost && !move.shield &&
				frame.after[id].next == p.next && frame.after[id].won == p.won {
				continue
			}
			original := move.thrust
			if move.shield {
				original = -1
			} else if move.boost {
				original = 650
			}
			for _, power := range []int{0, 200, -1, 650} {
				if power == original || power == 650 && (p.boosted != 0 || p.shieldtimer > 0) {
					continue
				}
				alt, altWin := gateEffect(t, id, power, h, false, 0)
				fmt.Fprintf(os.Stderr, "effect %d %d %d %d %d %d %d %d %d %d %d\n",
					t, id, original, power, h, actual[seat], actual[1-seat], alt[seat], alt[1-seat], win, altWin)
			}
		}
	}
	playerTimeout, contactMask = savedTimers, savedMask
}

func endGame(winner int, reason string) {
	if effectSeat >= 0 && len(effectHistory) > 0 {
		seat := effectSeat
		switch {
		case gatePowerLabels || gateJointLabels != nil:
			traceContacts, effectSeat = false, -1
			if gatePowerLabels {
				writeGatePowerLabels(seat)
			} else {
				writeGateJointLabels(seat)
			}
		default:
			writeGateEffects(seat)
		}
	}
	loser := 1 - winner
	if winner == drawWinner {
		winner, loser = -1, -1
	}
	fmt.Printf("###End %d %d %s %d %d %d %d %d %d %d %d %d %d %d\n", winner, loser, reason,
		firstHundred.turns, firstHundred.passed[0], firstHundred.passed[1],
		firstHundred.passed[2], firstHundred.passed[3], firstHundred.maxIdle[0], firstHundred.maxIdle[1],
		endPasses[0], endPasses[1], endPasses[2], endPasses[3])
	os.Exit(0)
}

func parseMove(line string) (playerMove, bool) {
	fields := strings.Fields(line)
	if len(fields) < 3 || fields[0][0] == '+' || fields[1][0] == '+' {
		return playerMove{}, false
	}
	x, errX := strconv.ParseInt(fields[0], 10, 32)
	y, errY := strconv.ParseInt(fields[1], 10, 32)
	if errX != nil || errY != nil {
		return playerMove{}, false
	}
	move := playerMove{target: point{float64(x), float64(y)}}
	switch fields[2] {
	case "SHIELD":
		move.shield = true
	case "BOOST":
		move.boost = true
	default:
		thrust, err := strconv.Atoi(fields[2])
		if err != nil || fields[2][0] < '0' || fields[2][0] > '9' || thrust > 200 {
			return playerMove{}, false
		}
		move.thrust = thrust
	}
	return move, true
}

func getPlayerInput(player int, scanner *bufio.Scanner) ([2]playerMove, bool) {
	var moves [2]playerMove
	fmt.Printf("###Output %d 2\n", player)
	for i := range moves {
		if !scanner.Scan() {
			return moves, false
		}
		move, ok := parseMove(scanner.Text())
		if !ok {
			return moves, false
		}
		moves[i] = move
	}
	return moves, true
}

func outputSetup(m gameMap, players int, laps int) {
	for player := 0; player < players; player++ {
		fmt.Printf("###Input %d\n", player)
		fmt.Println(laps)
		fmt.Println(len(m))
		for _, v := range m {
			fmt.Println(v.x, v.y)
		}
	}
}

func nativeAngle(a float64, unoriented bool) int {
	if unoriented {
		return -1
	}
	degrees := math.Mod(a*radToDeg, 360)
	if degrees < 0 {
		degrees += 360
	}
	return int(round(degrees))
}

func givePlayerOutput(g *game, player int, m gameMap) {
	pods := [4]int{0, 1, 2, 3}
	if player == 1 {
		pods = [4]int{2, 3, 0, 1}
	}
	fmt.Printf("###Input %d\n", player)
	for _, podN := range pods {
		p := &g[podN]
		fmt.Printf("%d %d %d %d %d %d\n", int(p.p.x), int(p.p.y), int(p.s.x), int(p.s.y), nativeAngle(p.angle, p.unoriented), p.next%len(m))
		//		fmt.Fprintf(os.Stderr, "%d %d %d %d %d %d\n", int(p.p.x), int(p.p.y), int(p.s.x), int(p.s.y), int(round(p.angle*radToDeg)), p.next)
	}
}
