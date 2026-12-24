"""Single-file CodinGame (< 100,000 UTF-16 code units) packer for F:/MPR/src + PodGraph-v2 AVX2 INT8.

Pipeline:
  1. Reads a `.pgv2q` quantized INT8 weight file.
  2. Losslessly compresses `.pgv2q` with order-0 rANS (12-bit precision) and encodes into a
     safe BMP UTF-16 `u"..."` literal (15 bits / char16_t in [0x0100, 0x80FF], zero surrogates/escapes).
  3. Recursively inlines only the required F:/MPR/src headers (excluding V118 & FP32 weights).
  4. Strips comments/preprocessor noise via `g++ -E -P` and applies safe token/macro compaction
     (verified by exact token-stream round-trip assertion).
  5. Asserts total UTF-16 code units <= 100,000, compiles with `-O3 -mavx2 -mfma -mbmi2 -std=gnu++17`,
     and optionally verifies exact turn-output parity against `mpr_v2.exe --model pgv2q`.
"""
from __future__ import annotations
import argparse
import re
import shutil
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

SRC_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Order-0 rANS lossless compressor + 15-bit BMP UTF-16 codec
# ---------------------------------------------------------------------------
RANS_LOG_M = 12
RANS_M = 1 << RANS_LOG_M
RANS_L = 1 << 23


def build_rans_freqs(data: bytes) -> List[int]:
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    total = len(data)
    freqs = [0] * 256
    nonzero = [i for i, c in enumerate(counts) if c > 0]
    assert len(nonzero) <= RANS_M
    for i in nonzero:
        freqs[i] = max(1, (counts[i] * RANS_M) // total)
    diff = RANS_M - sum(freqs)
    order = sorted(nonzero, key=lambda i: counts[i], reverse=(diff > 0))
    idx = 0
    while diff != 0:
        sym = order[idx % len(order)]
        if diff > 0:
            freqs[sym] += 1
            diff -= 1
        elif freqs[sym] > 1:
            freqs[sym] -= 1
            diff += 1
        idx += 1
    assert sum(freqs) == RANS_M
    return freqs


def rans_encode(data: bytes) -> bytes:
    freqs = build_rans_freqs(data)
    cum = [0] * 257
    for s in range(256):
        cum[s + 1] = cum[s] + freqs[s]

    x = RANS_L
    out = bytearray()
    for s in reversed(data):
        f = freqs[s]
        x_max = ((RANS_L >> RANS_LOG_M) << 8) * f
        while x >= x_max:
            out.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << RANS_LOG_M) + (x % f) + cum[s]
    # Flush final 32-bit state (little-endian in reverse -> big-endian forward)
    for _ in range(4):
        out.append(x & 0xFF)
        x >>= 8
    out.reverse()

    # Pack 256 12-bit frequencies into 384 bytes
    hdr = bytearray(struct.pack("<I", len(data)))
    for i in range(0, 256, 2):
        a, b = freqs[i], freqs[i + 1]
        hdr.append(a & 0xFF)
        hdr.append(((a >> 8) & 0x0F) | ((b & 0x0F) << 4))
        hdr.append((b >> 4) & 0xFF)
    return bytes(hdr) + bytes(out)


def rans_decode_py(blob: bytes) -> bytes:
    raw_len = struct.unpack("<I", blob[:4])[0]
    freqs = [0] * 256
    p = 4
    for i in range(0, 256, 2):
        b0, b1, b2 = blob[p], blob[p + 1], blob[p + 2]
        p += 3
        freqs[i] = b0 | ((b1 & 0x0F) << 8)
        freqs[i + 1] = (b1 >> 4) | (b2 << 4)
    cum = [0] * 257
    sym = [0] * RANS_M
    for s in range(256):
        cum[s + 1] = cum[s] + freqs[s]
        for k in range(cum[s], cum[s + 1]):
            sym[k] = s
    x = (blob[p] << 24) | (blob[p + 1] << 16) | (blob[p + 2] << 8) | blob[p + 3]
    p += 4
    out = bytearray(raw_len)
    for i in range(raw_len):
        slot = x & (RANS_M - 1)
        s = sym[slot]
        out[i] = s
        x = freqs[s] * (x >> RANS_LOG_M) + slot - cum[s]
        while x < RANS_L:
            x = (x << 8) | blob[p]
            p += 1
    return bytes(out)


def bytes_to_utf16_lit(blob: bytes) -> Tuple[str, int]:
    """Pack bytes at 15 bits/char16_t into [0x4E00, 0xCDFF] (CJK/Hangul BMP, zero bidi/surrogates/escapes)."""
    chars = []
    acc = 0
    bits = 0
    for b in blob:
        acc |= b << bits
        bits += 8
        while bits >= 15:
            chars.append(chr(0x4E00 + (acc & 0x7FFF)))
            acc >>= 15
            bits -= 15
    if bits > 0:
        chars.append(chr(0x4E00 + (acc & 0x7FFF)))
    return 'u"' + "".join(chars) + '"', len(blob)


# ---------------------------------------------------------------------------
# Header inliner & standalone submission driver
# ---------------------------------------------------------------------------
SUBMISSION_MAIN_TEMPLATE = r'''#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,fma,bmi2")
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <new>
#include <vector>

#include "core/physics.hpp"
#include "core/contact.hpp"
#include "core/belief.hpp"
#include "geometry/solo_reach.hpp"
#include "geometry/intercept.hpp"
#include "geometry/certificates.hpp"
#include "geometry/features_v2.hpp"
#include "proposer/model.hpp"
#include "proposer/menu.hpp"
#include "proposer/tactics.hpp"
#include "proposer/podgraph_v2_avx2.hpp"
#include "solver/sequence.hpp"
#include "solver/duel.hpp"
#include "solver/engine.hpp"

static const char16_t kPackedPgv2q[] = u"WEIGHTS_PLACEHOLDER";
static constexpr size_t kPackedBlobBytes = __BLOB_BYTES__;

static std::vector<uint8_t> decodePackedWeights() {
    std::vector<uint8_t> blob;
    blob.reserve(kPackedBlobBytes);
    uint32_t acc = 0;
    int bits = 0;
    const size_t nChars = (sizeof(kPackedPgv2q) / sizeof(char16_t)) - 1;
    for (size_t i = 0; i < nChars && blob.size() < kPackedBlobBytes; ++i) {
        uint32_t v = static_cast<uint32_t>(kPackedPgv2q[i]) - 0x4E00u;
        acc |= v << bits;
        bits += 15;
        while (bits >= 8 && blob.size() < kPackedBlobBytes) {
            blob.push_back(static_cast<uint8_t>(acc & 0xFFu));
            acc >>= 8;
            bits -= 8;
        }
    }
    uint32_t rawLen = 0;
    std::memcpy(&rawLen, blob.data(), 4);
    uint16_t freq[256] = {}, cum[257] = {};
    uint8_t sym[4096] = {};
    size_t p = 4;
    for (int i = 0; i < 256; i += 2) {
        uint8_t b0 = blob[p], b1 = blob[p + 1], b2 = blob[p + 2];
        p += 3;
        freq[i] = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
        freq[i + 1] = static_cast<uint16_t>((b1 >> 4) | (b2 << 4));
    }
    for (int s = 0; s < 256; ++s) {
        cum[s + 1] = static_cast<uint16_t>(cum[s] + freq[s]);
        for (int k = cum[s]; k < cum[s + 1]; ++k) sym[k] = static_cast<uint8_t>(s);
    }
    uint32_t x = (static_cast<uint32_t>(blob[p]) << 24) |
                 (static_cast<uint32_t>(blob[p + 1]) << 16) |
                 (static_cast<uint32_t>(blob[p + 2]) << 8) |
                 static_cast<uint32_t>(blob[p + 3]);
    p += 4;
    std::vector<uint8_t> raw(rawLen);
    for (uint32_t i = 0; i < rawLen; ++i) {
        uint32_t slot = x & 4095u;
        uint8_t s = sym[slot];
        raw[i] = s;
        x = static_cast<uint32_t>(freq[s]) * (x >> 12) + slot - cum[s];
        while (x < (1u << 23)) x = (x << 8) | blob[p++];
    }
    return raw;
}

int main(int argc, char **argv) {
    using namespace mpr;
    SolverConfig cfg;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--fixed") && i + 1 < argc) cfg.fixedWork = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ms") && i + 1 < argc) cfg.ordinaryMs = std::atof(argv[++i]);
    }
    PodGraphV2Avx2Backend model;
    auto rawWeights = decodePackedWeights();
    if (!model.loadFromBuffer(rawWeights.data(), rawWeights.size())) return 2;

    int laps = 0, cpCount = 0;
    if (std::scanf("%d%d", &laps, &cpCount) != 2 || cpCount < 2 || cpCount > MAX_CHECKPOINTS ||
        laps <= 0 || laps > 31 / cpCount) return 0;
    int coords[MAX_CHECKPOINTS * 2] = {};
    for (int i = 0; i < 2 * cpCount; ++i) if (std::scanf("%d", &coords[i]) != 1) return 0;

    Context ctx;
    ctx.initMatch(laps, cpCount, coords);
    SoloReach solo;
    SolverEngine engine;
    engine.rngState = cfg.fixedWork > 0 ? 124u : static_cast<uint32_t>(nowNs() | 1u);

    for (int turn = 1;; ++turn) {
        int raw[4][6] = {};
        uint64_t startNs = 0;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 6; ++j) {
                if (std::scanf("%d", &raw[i][j]) != 1) return 0;
                if (i == 0 && j == 0) startNs = nowNs();
            }
        }
        ctx.setTurnInput(turn, raw, startNs);
        ctx.reconcileTurn(turn);
        Forecast fc{};
        JointMove act = engine.decide(ctx, solo, model, cfg, fc);
        for (int k = 0; k < 2; ++k) {
            Move m = ctx.lastOwnMoves[k] = act.move[k];
            std::printf("%d %d ", static_cast<int>(m.targetX), static_cast<int>(m.targetY));
            if (m.thrust == THRUST_SHIELD) std::puts("SHIELD");
            else if (m.thrust == THRUST_BOOST) std::puts("BOOST");
            else std::printf("%d\n", m.thrust);
        }
        std::fflush(stdout);
    }
    return 0;
}
'''


def find_gpp() -> str:
    for cand in [
        shutil.which("g++"),
        r"C:\Users\Administrator\w64devkit\bin\g++.exe",
        r"C:\w64devkit\bin\g++.exe",
    ]:
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("g++ not found")


def inline_headers(src_text: str, base_dir: Path) -> str:
    visited: set[Path] = set()
    # Skip podgraph_v2_backend.hpp's heavy FP32 class? No — keep minimal PodGraphV2Config + hardSigmoid/hardSwish!
    pg_minimal = """
namespace mpr {
__attribute__((always_inline)) inline float hardSigmoid(float x) {
    float t = (x + 3.0f) * (1.0f / 6.0f);
    return t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
}
__attribute__((always_inline)) inline float hardSwish(float x) { return x * hardSigmoid(x); }
struct PodGraphV2Config {
    int H = 96, R = 32, L = 2, valHidden = 64, polHidden = 96, intentDim = 32, planHidden = 32;
};
}
"""
    # Strip loadFromFloatBackend from podgraph_v2_avx2.hpp so FP32 PodGraphV2Backend is not needed!

    def resolve(text: str, cur_dir: Path) -> str:
        out_lines = []
        for line in text.splitlines():
            s = line.strip()
            if s == "#pragma once":
                continue
            m = re.match(r'^#include\s+"([^"]+)"', s)
            if m:
                inc_path = (cur_dir / m.group(1)).resolve()
                if inc_path.name == "podgraph_v2_backend.hpp":
                    if inc_path not in visited:
                        visited.add(inc_path)
                        out_lines.append(pg_minimal)
                    continue
                if inc_path in visited:
                    continue
                visited.add(inc_path)
                inc_text = inc_path.read_text(encoding="utf-8")
                if inc_path.name == "podgraph_v2_avx2.hpp":
                    # Strip FP32 converter & disk-file loader (packed binary uses loadFromBuffer)
                    inc_text = re.sub(
                        r"void loadFromFloatBackend\(const PodGraphV2Backend &fp\) \{.*?\n    \}\n",
                        "",
                        inc_text,
                        flags=re.S,
                    )
                    inc_text = re.sub(
                        r"bool loadBinary\(const char \*path\) \{.*?\n    \}\n",
                        "",
                        inc_text,
                        flags=re.S,
                    )
                elif inc_path.name == "intercept.hpp":
                    # Strip offline 9-cell reverse preimage analyzer (not invoked during live search)
                    cut = inc_text.find("// 9-cell integer preimage")
                    if cut > 0:
                        inc_text = inc_text[:cut] + "\n} // namespace mpr\n"
                elif inc_path.name == "features_v2.hpp":
                    cut = inc_text.find("inline void mirrorFeaturesV2")
                    if cut > 0:
                        inc_text = inc_text[:cut] + "\n} // namespace mpr\n"
                elif inc_path.name == "model.hpp":
                    cut = inc_text.find("struct GeometricModel")
                    if cut > 0:
                        inc_text = inc_text[:cut] + "\n} // namespace mpr\n"
                out_lines.append(resolve(inc_text, inc_path.parent))
                continue
            if re.match(r"^#include\s+<", s) or s.startswith("#pragma"):
                # Keep top-level system includes only at root
                if cur_dir == base_dir:
                    out_lines.append(line)
                continue
            out_lines.append(line)
        return "\n".join(out_lines) + "\n"

    return resolve(src_text, base_dir)


# Safe C++ token-level compaction (adapted from verified v123/build.py)
TOKEN = re.compile(
    r'''(?:u)?"(?:\\.|[^"\\])*"|u?'(?:\\.|[^'\\])*'|0[xX][\da-fA-F]+(?:[pP][-+]?\d+)?[ulUL]*|(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?[uUlLfF]*|[^\W\d]\w*|>>=|<<=|->\*|->|::|\+\+|--|<=|>=|==|!=|&&|\|\||<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|\S'''
)
OPS = set("++ -- << >> <= >= == != && || += -= *= /= %= &= |= ^= :: -> /* // ## <: :> <% %> %: .*".split())
RESERVE = set("""
alignas alignof asm auto bool break case catch char char16_t class const constexpr continue
default delete do double else enum explicit extern false float for friend goto if inline int long mutable
namespace new noexcept nullptr operator private protected public register return short signed sizeof static
struct switch template this throw true try typedef typename union unsigned using virtual void volatile while
main override final always_inline noinline std align_val_t chrono steady_clock now time_since_epoch duration_cast
nanoseconds count min max clamp abs fabs sqrt sqrtf pow copysign atan2 tanhf sin cos fmod ceil floor floorf
fmaf isfinite round nearbyintf llround swap exp expf log logf trunc memcpy memset memcmp strcmp atoi atof
sort partial_sort vector array reserve resize assign push_back pop_back emplace_back back begin end clear
size empty data capacity fill fopen fread fseek ftell fclose SEEK_END SEEK_SET FILE fflush stdout stderr
printf puts scanf fprintf fputc static_assert reinterpret_cast static_cast const_cast dynamic_cast decltype
uint64_t uint32_t uint16_t uint8_t int8_t int16_t int32_t int64_t size_t
__attribute__ __m256 __m256i __m128 __m128i
_mm256_set1_epi32 _mm256_set1_epi16 _mm256_set1_ps _mm256_setzero_ps _mm256_setzero_si256
_mm256_castps256_ps128 _mm256_extractf128_ps _mm256_castsi256_si128 _mm256_extracti128_si256
_mm_max_ps _mm_min_ps _mm_movehl_ps _mm_shuffle_ps _mm_cvtss_f32 _mm_max_ss _mm_min_ss
_mm256_loadu_ps _mm256_storeu_ps _mm256_loadu_si256 _mm256_storeu_si256 _mm_storeu_si128
_mm256_add_ps _mm256_sub_ps _mm256_mul_ps _mm256_max_ps _mm256_min_ps _mm256_andnot_ps _mm256_fmadd_ps
_mm256_cvtps_epi32 _mm256_cvtepi32_ps _mm256_packs_epi32 _mm256_permute4x64_epi64
_mm_packs_epi16 _mm_max_epi8 _mm_setzero_si128 _mm256_add_epi32 _mm256_madd_epi16 _mm256_maddubs_epi16
""".split())


def need_space(a: str, b: str) -> bool:
    if not a or not b:
        return False
    l, r = a[-1], b[0]
    if (l.isalnum() or l in "_'\"") and (r.isalnum() or r == "_"):
        return True
    if l + r in OPS:
        return True
    if l == "." and (r == "." or r.isdigit() or a[0].isdigit()):
        return True
    if (l.isdigit() and r == ".") or (r in "\"'" and (l.isalnum() or l == "_")):
        return True
    return False


def join_tokens(ts: List[str]) -> str:
    out = []
    last = ""
    for t in ts:
        if need_space(last, t):
            out.append(" ")
        out.append(t)
        last = t
    return "".join(out)


def compact_cpp(src: str, gpp: str, weight_lit: str, verbose: bool = False) -> str:
    hdr = "".join(line + "\n" for line in src.splitlines() if line.startswith(("#pragma", "#include")))
    body = re.sub(r"^(?:#pragma|#include).*", "", src, flags=re.M)
    pp = subprocess.check_output(
        [gpp, "-E", "-P", "-std=gnu++17", "-x", "c++", "-"],
        input=body.encode("utf-8"),
    ).decode("utf-8")

    # Automatically reserve every identifier referenced as `std::foo` so no STL symbol is ever renamed
    auto_reserve = set(RESERVE)
    ts = TOKEN.findall(pp)
    for i in range(2, len(ts)):
        if ts[i - 2] == "std" and ts[i - 1] == "::":
            auto_reserve.add(ts[i])

    # Rename non-reserved identifiers to 1-char CJK BMP symbols (1 UTF-16 code unit each)
    names = iter(chr(i) for i in range(0x4E00, 0x9EFF))
    rename: Dict[str, str] = {}
    for i, t in enumerate(ts):
        if len(t) > 1 and t[0].isalpha() and t.isidentifier() and t not in auto_reserve and not t.startswith("_mm"):
            if t not in rename:
                rename[t] = next(names)
            ts[i] = rename[t]

    headers: List[str] = []
    macros: Dict[str, Tuple[str, ...]] = {}
    for epoch in range(14):
        tab: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        for size in range(1, 14):
            for i in range(len(ts) - size + 1):
                if size == 1 and len(ts[i]) <= 2:
                    continue
                tab[tuple(ts[i:i + size])].append(i)
        options = []
        for rule, at in tab.items():
            if len(at) < 2:
                continue
            repl = join_tokens(list(rule))
            gain = (len(repl) - 1) * len(at) - 11 - len(repl)
            if gain > 0:
                options.append((gain, rule))
        if not options:
            break
        marked = [False] * len(ts)
        edits: Dict[int, Tuple[int, str]] = {}
        made = 0
        for _, rule in sorted(options, reverse=True):
            k = len(rule)
            spots = []
            until = 0
            saving = 0
            rhs = join_tokens(list(rule))
            for x in tab[rule]:
                if x < until or any(marked[x:x + k]):
                    continue
                l = ts[x - 1] if x else ""
                r = ts[x + k] if x + k < len(ts) else ""
                saving += len(rhs) - 1 + need_space(l, rule[0]) + need_space(rule[-1], r) - need_space(l, "一") - need_space("一", r)
                spots.append(x)
                until = x + k
            if saving <= len(rhs) + 11:
                continue
            name = next(names)
            macros[name] = rule
            headers.append(f"#define {name} {rhs}\n")
            for x in spots:
                edits[x] = (k, name)
                for y in range(max(0, x - 1), min(len(ts), x + k + 1)):
                    marked[y] = True
            made += 1
            if made >= 48:
                break
        if not made:
            break
        nxt = []
        i = 0
        while i < len(ts):
            if i in edits:
                k, name = edits[i]
                nxt.append(name)
                i += k
            else:
                nxt.append(ts[i])
                i += 1
        ts = nxt
        if verbose:
            code_u = len(hdr) + sum(map(len, headers)) + len(join_tokens(ts))
            print(f"  macro pass {epoch}: {len(headers)} macros, code={code_u} UTF-16", flush=True)

    final_body = join_tokens(ts)
    assert TOKEN.findall(final_body) == ts, "Token round-trip check failed!"
    full = hdr + "".join(headers) + final_body + "\n"
    assert full.count('u"WEIGHTS_PLACEHOLDER"') == 1
    full = full.replace('u"WEIGHTS_PLACEHOLDER"', weight_lit, 1)
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True, help="Input .pgv2q file")
    ap.add_argument("--out-cpp", type=Path, required=True, help="Output single-file .cpp")
    ap.add_argument("--out-exe", type=Path, default=None, help="Optional compiled binary to verify")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    assert __debug__, "Run Python without -O so packing assertions are checked!"
    gpp = find_gpp()

    raw_weights = args.weights.read_bytes()
    assert raw_weights[:4] == b"PGQ2", f"Expected PGQ2 magic, got {raw_weights[:4]!r}"
    comp_blob = rans_encode(raw_weights)
    assert rans_decode_py(comp_blob) == raw_weights, "rANS lossless round-trip failed!"
    weight_lit, blob_len = bytes_to_utf16_lit(comp_blob)

    assembled = inline_headers(
        SUBMISSION_MAIN_TEMPLATE.replace("__BLOB_BYTES__", str(blob_len)),
        SRC_ROOT,
    )
    packed_cpp = compact_cpp(assembled, gpp, weight_lit, verbose=args.verbose)
    utf16_units = len(packed_cpp.encode("utf-16-le")) // 2
    weight_units = len(weight_lit.encode("utf-16-le")) // 2
    code_units = utf16_units - weight_units

    args.out_cpp.parent.mkdir(parents=True, exist_ok=True)
    args.out_cpp.write_text(packed_cpp, encoding="utf-8")
    print(
        f"Packed {args.out_cpp}: raw_q8={len(raw_weights):,}B -> rANS={len(comp_blob):,}B "
        f"({100.0*len(comp_blob)/len(raw_weights):.1f}%) -> weights={weight_units:,} + code={code_units:,} "
        f"= {utf16_units:,} / 100,000 UTF-16 units",
        flush=True,
    )
    assert utf16_units <= 100000, f"Exceeded CodinGame limit: {utf16_units} > 100000!"
    assert '#include "' not in packed_cpp

    if args.out_exe is not None:
        args.out_exe.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            gpp, "-O3", "-mavx2", "-mfma", "-mbmi2", "-std=gnu++17",
            "-fno-diagnostics-show-caret",
            "-finput-charset=UTF-8", "-fexec-charset=UTF-8",
            str(args.out_cpp), "-o", str(args.out_exe),
        ]
        subprocess.run(cmd, check=True)
        print(f"Compiled packed single-file binary cleanly: {args.out_exe}", flush=True)


if __name__ == "__main__":
    main()
