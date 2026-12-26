import os
import sys
from math import exp

sys.setrecursionlimit(10000)


def solve_one(U, masks):
    """Exact minimum set cover size, or -1 if impossible.

    Method: greedy upper bound; a fractional-packing (LP dual) lower bound
    approximated by multiplicative weights, giving element weights w with
    sum_{e in S} w_e <= 1 for every set S; then depth-first decision search
    for a cover of size lb, lb+1, ... branching on the uncovered element
    with fewest covering sets, candidates ordered by covered weight, and
    pruned by the remaining weight bound.
    """
    full = (1 << U) - 1
    if full == 0:
        return 0
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    # Keep only maximal sets: a set contained in another is never better
    # when every set costs 1.  (Skipped when all sets have the same size,
    # where only duplicates could be dominated and those are already gone.)
    sizes = [m.bit_count() for m in masks]
    if min(sizes) != max(sizes):
        order = sorted(range(len(masks)), key=lambda i: -sizes[i])
        keep = []
        for i in order:
            m = masks[i]
            for k in keep:
                if m & ~k == 0:
                    break
            else:
                keep.append(m)
        masks = keep
        sizes = [m.bit_count() for m in masks]
    maxsize = max(sizes)

    sets = []            # element list per set
    elem = [[] for _ in range(U)]        # set indices covering each element
    elem_masks = [[] for _ in range(U)]  # set masks covering each element
    for j, m in enumerate(masks):
        st = []
        mm = m
        while mm:
            l = mm & -mm
            e = l.bit_length() - 1
            st.append(e)
            elem[e].append(j)
            elem_masks[e].append(m)
            mm ^= l
        sets.append(st)
    deg = [len(x) for x in elem]
    order_bits = [(1 << e, e) for e in sorted(range(U), key=lambda e: deg[e])]

    # Packing lower bound: elements no two of which share a set each need
    # a distinct set.
    co = [0] * U
    for e in range(U):
        c = 0
        for m in elem_masks[e]:
            c |= m
        co[e] = c
    blocked = 0
    lb = 0
    for e in sorted(range(U), key=lambda e: co[e].bit_count()):
        bit = 1 << e
        if not blocked & bit:
            lb += 1
            blocked |= co[e]
    # Largest-sizes lower bound.
    s = 0
    for i, x in enumerate(sorted(sizes, reverse=True), 1):
        s += x
        if s >= U:
            if i > lb:
                lb = i
            break

    # Greedy upper bounds: max gain, and max gain plus a static rarity term.
    rarity = [sum(0.3 / deg[e] for e in st) for st in sets]
    ub = U + 1
    for use_rar in (0, 1):
        unc = full
        cnt = 0
        while unc:
            bg = -1e18
            bm = 0
            if use_rar:
                for m, r in zip(masks, rarity):
                    g = (m & unc).bit_count()
                    if g:
                        sc = g + r
                        if sc > bg:
                            bg = sc
                            bm = m
            else:
                for m in masks:
                    g = (m & unc).bit_count()
                    if g > bg:
                        bg = g
                        bm = m
            unc &= ~bm
            cnt += 1
        if cnt < ub:
            ub = cnt
    if lb >= ub:
        return ub

    # Multiplicative weights for the fractional packing LP:
    #   maximise sum_e w_e  subject to  sum_{e in S} w_e <= 1 for all sets S.
    # Maintain a distribution y over elements; repeatedly shrink the
    # weights of the elements of the currently heaviest set.  At any point
    # y / max_S sum_{e in S} y_e is dual feasible, with value
    # sum(y) / max_S sum_{e in S} y_e; keep the best snapshot seen.
    y = [1.0 / U] * U
    sv = [0.0] * len(sets)
    for j, st in enumerate(sets):
        tot = 0.0
        for e in st:
            tot += y[e]
        sv[j] = tot
    ysum = 1.0
    best = 0.0
    besty = y[:]
    bestmx = max(sv)
    done = False
    for eta, iters in ((0.4, 55), (0.2, 50), (0.1, 40), (0.05, 30), (0.025, 25)):
        if done:
            break
        frac = 1.0 - exp(-eta)
        for _ in range(iters):
            mx = max(sv)
            bound = ysum / mx
            if bound > best:
                best = bound
                besty = y[:]
                bestmx = mx
                if best > ub - 1:
                    done = True
                    break
            j = sv.index(mx)
            for e in sets[j]:
                delta = y[e] * frac
                y[e] -= delta
                ysum -= delta
                for jj in elem[e]:
                    sv[jj] -= delta

    SCALE = 4096
    wint = [int(v / bestmx * SCALE) for v in besty]
    Wroot = sum(wint)
    lbw = -(-Wroot // SCALE)
    if lbw > lb:
        lb = lbw
    if lb >= ub:
        return ub

    # Chunk tables: weight of any mask in five 8-bit lookups.
    tabs = []
    for c in range(4):
        base = 10 * c
        tab = [0]
        for b in range(10):
            idx = base + b
            w = wint[idx] if idx < U else 0
            tab += [t + w for t in tab]
        tabs.append(tab)
    T0, T1, T2, T3 = tabs

    memo = {}

    def dfs(unc, slots, W, elem_masks=elem_masks, order_bits=order_bits,
            memo=memo, maxsize=maxsize, SCALE=SCALE,
            T0=T0, T1=T1, T2=T2, T3=T3):
        if not unc:
            return True
        if W > slots * SCALE:
            return False
        pc = unc.bit_count()
        if pc <= slots:
            return True
        if pc > slots * maxsize:
            return False
        for bit, e in order_bits:
            if unc & bit:
                break
        if slots == 1:
            for m in elem_masks[e]:
                if unc & ~m == 0:
                    return True
            return False
        if slots == 2:
            for m in elem_masks[e]:
                gm = m & unc
                rem = unc ^ gm
                if not rem:
                    return True
                if rem.bit_count() > maxsize:
                    continue
                cw = W - (T0[gm & 1023] + T1[(gm >> 10) & 1023] +
                          T2[(gm >> 20) & 1023] + T3[gm >> 30])
                if cw > SCALE:
                    continue
                for bit2, e2 in order_bits:
                    if rem & bit2:
                        break
                for m2 in elem_masks[e2]:
                    if rem & ~m2 == 0:
                        return True
            return False
        f = memo.get(unc)
        if f is not None and f >= slots:
            return False
        lim = (slots - 1) * SCALE
        lst = []
        for m in elem_masks[e]:
            gm = m & unc
            cw = W - (T0[gm & 1023] + T1[(gm >> 10) & 1023] +
                      T2[(gm >> 20) & 1023] + T3[gm >> 30])
            if cw <= lim:
                lst.append((cw, gm, m))
        lst.sort()
        if slots == 3:
            for cw, gm, m in lst:
                if dfs(unc & ~m, 2, cw):
                    return True
            memo[unc] = slots
            return False
        filt = []
        for cw, gm, m in lst:
            for cw2, gm2, m2 in filt:
                if gm & ~gm2 == 0:
                    break
            else:
                filt.append((cw, gm, m))
        for cw, gm, m in filt:
            if dfs(unc & ~m, slots - 1, cw):
                return True
        memo[unc] = slots
        return False

    for k in range(lb, ub):
        if dfs(full, k, Wroot):
            return k
    return ub


BITS = [1 << e for e in range(256)]


def solve_bytes(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    i = 1
    out = []
    for _ in range(nums[0]):
        if i + 1 >= len(nums):
            break
        U = nums[i]
        M = nums[i + 1]
        i += 2
        masks = []
        for _ in range(M):
            k = nums[i]
            i += 1
            mask = 0
            for _ in range(k):
                mask |= BITS[nums[i]]
                i += 1
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    return ("\n".join(out) + ("\n" if out else "")).encode()


def main():
    # Grader mode: one file /input/<id>.in -> /output/<id>.out.
    # Local mode: stdin -> stdout.
    try:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        result = solve_bytes(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "wb") as fh:
            fh.write(result)
    else:
        sys.stdout.buffer.write(solve_bytes(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
