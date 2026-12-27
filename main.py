import os
import sys
from math import exp

sys.setrecursionlimit(10000)

BUDGET = 400


class _Restart(Exception):
    pass


def solve_one(U, masks):
    """Exact minimum set cover size, or -1 if impossible.

    Method: greedy upper bound; a fractional-packing (LP dual) lower bound
    approximated by multiplicative weights, giving element weights w with
    sum_{e in S} w_e <= 1 for every set S; then depth-first decision search
    for a cover of size lb, lb+1, ... branching on the uncovered element
    with fewest covering sets, candidates ordered by covered weight, and
    pruned by the remaining weight bound.  Elements are renumbered by
    degree so the branch element is the lowest set bit; MWU stops early
    once its bound exceeds ub-2, and hard searches restart with alternate
    candidate orderings and, if needed, finer MWU weights.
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
        pairs = sorted(zip(sizes, masks), reverse=True)
        keep = []
        keep_comp = []
        i = 0
        npairs = len(pairs)
        while i < npairs:
            j = i + 1
            sz = pairs[i][0]
            while j < npairs and pairs[j][0] == sz:
                j += 1
            survivors = []
            for _sz, m in pairs[i:j]:
                for kc in keep_comp:
                    if not m & kc:
                        break
                else:
                    survivors.append(m)
            keep += survivors
            keep_comp += [~m for m in survivors]
            i = j
        masks = keep
        sizes = [m.bit_count() for m in masks]
    maxsize = max(sizes)

    deg0 = [0] * U
    for m in masks:
        mm = m
        while mm:
            l = mm & -mm
            deg0[l.bit_length() - 1] += 1
            mm ^= l
    perm = sorted(range(U), key=deg0.__getitem__)  # new index -> old element
    inv = [0] * U
    for new_e, old_e in enumerate(perm):
        inv[old_e] = new_e
    sets = []            # element list per set
    elem = [[] for _ in range(U)]        # set indices covering each element
    elem_masks = [[] for _ in range(U)]  # set masks covering each element
    co = [0] * U
    new_masks = []
    for j, m in enumerate(masks):
        st = []
        nm = 0
        mm = m
        while mm:
            l = mm & -mm
            e = inv[l.bit_length() - 1]
            st.append(e)
            nm |= 1 << e
            elem[e].append(j)
            mm ^= l
        for e in st:
            elem_masks[e].append(nm)
            co[e] |= nm
        sets.append(st)
        new_masks.append(nm)
    masks = new_masks
    deg = [len(x) for x in elem]

    # Packing lower bound: elements no two of which share a set each need
    # a distinct set.
    blocked = 0
    lb = 0
    cocnt = [c.bit_count() for c in co]
    for e in sorted(range(U), key=cocnt.__getitem__):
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
    inv_deg = [0.3 / d for d in deg]
    rarity = [sum(map(inv_deg.__getitem__, st)) for st in sets]
    mr = list(zip(masks, rarity))
    bc = int.bit_count
    ub = U + 1
    for use_rar in (0, 1):
        unc = full
        cnt = 0
        while unc:
            bg = -1e18
            bm = 0
            if use_rar:
                for m, r in mr:
                    g = bc(m & unc)
                    if g:
                        sc = g + r
                        if sc > bg:
                            bg = sc
                            bm = m
            else:
                for m in masks:
                    g = bc(m & unc)
                    if g > bg:
                        bg = g
                        bm = m
            unc &= ~bm
            cnt += 1
        if cnt < ub:
            ub = cnt
        if ub <= lb + 1:
            break
    if lb >= ub:
        return ub

    # Multiplicative weights for the fractional packing LP:
    #   maximise sum_e w_e  subject to  sum_{e in S} w_e <= 1 for all sets S.
    # Maintain a distribution y over elements; repeatedly shrink the
    # weights of the elements of the currently heaviest set.  At any point
    # y / max_S sum_{e in S} y_e is dual feasible, with value
    # sum(y) / max_S sum_{e in S} y_e; keep the best snapshot seen.
    # Stage A is a shorter, hotter MWU schedule (100 iterations,
    # eta x1.5 vs v3) and stops early once the bound exceeds
    # ub-2.125 (the lower bound
    # cannot rise further unless it closes the gap entirely); if the
    # search then proves hard, stage B continues MWU for finer weights.
    y = [1.0 / U] * U
    sv = [0.0] * len(sets)
    for j, st in enumerate(sets):
        tot = 0.0
        for e in st:
            tot += y[e]
        sv[j] = tot
    state = [1.0, 0.0, y[:], max(sv)]  # ysum, best, besty, bestmx

    def run_mwu(schedule, stop_above):
        ysum, best, besty, bestmx = state
        for eta, iters in schedule:
            frac = 1.0 - exp(-eta)
            for _ in range(iters):
                mx = max(sv)
                bound = ysum / mx
                if bound > best:
                    best = bound
                    besty = y[:]
                    bestmx = mx
                    if best > stop_above:
                        state[:] = ysum, best, besty, bestmx
                        return
                j = sv.index(mx)
                for e in sets[j]:
                    delta = y[e] * frac
                    y[e] -= delta
                    ysum -= delta
                    for jj in elem[e]:
                        sv[jj] -= delta
        state[:] = ysum, best, besty, bestmx

    SCALE = 4096
    memo = {}
    cache = [None, 0, None]

    def search(k, caps):
        """Decision search for a cover of size k with current weights.

        caps is a sequence of (mode, node budget) attempts; candidate
        tie-ordering has a chaotic effect on tree size, so attempts
        alternate orderings (mode 0: tie by covered mask, 1: by gain).
        The failure memo is exact and stays valid across
        attempts and across weight changes.  Returns True/False, or None
        if every attempt exhausted its budget.
        """
        if cache[0] is not state[2]:
            wint = [int(v / state[3] * SCALE) for v in state[2]]
            # Chunk tables: weight of any mask in five 8-bit lookups
            # (cheaper to build than 10-bit tables; one extra lookup).
            tabs = []
            for c in range(5):
                base = 8 * c
                tab = [0]
                for b in range(8):
                    idx = base + b
                    w = wint[idx] if idx < U else 0
                    tab += [t + w for t in tab]
                tabs.append(tab)
            cache[:] = state[2], sum(wint), tabs
        Wroot = cache[1]
        if Wroot > k * SCALE:
            return False
        T0, T1, T2, T3, T4 = cache[2]

        def dfs(unc, slots, W, mode, budget, elem_masks=elem_masks,
                memo=memo, maxsize=maxsize, SCALE=SCALE, Ulim=U,
                T0=T0, T1=T1, T2=T2, T3=T3, T4=T4):
            budget[0] -= 1
            if budget[0] < 0:
                raise _Restart
            if not unc:
                return True
            if slots <= 3 or slots * maxsize < Ulim:
                pc = unc.bit_count()
                if pc <= slots:
                    return True
                if pc > slots * maxsize:
                    return False
            # Elements are renumbered by degree ascending, so the lowest
            # set bit is an uncovered element with fewest covering sets.
            e = (unc & -unc).bit_length() - 1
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
                    cw = W - (T0[gm & 255] + T1[(gm >> 8) & 255] +
                              T2[(gm >> 16) & 255] + T3[(gm >> 24) & 255] + T4[gm >> 32])
                    if cw > SCALE:
                        continue
                    e2 = (rem & -rem).bit_length() - 1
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
                cw = W - (T0[gm & 255] + T1[(gm >> 8) & 255] +
                          T2[(gm >> 16) & 255] + T3[(gm >> 24) & 255] + T4[gm >> 32])
                if cw <= lim:
                    tie = gm if mode == 0 else gm.bit_count()
                    lst.append((cw, tie, unc ^ gm))
            lst.sort()
            if slots == 3:
                for cw, _tie, child in lst:
                    if not child or child.bit_count() <= 2:
                        return True
                    e2 = (child & -child).bit_length() - 1
                    for m in elem_masks[e2]:
                        rem = child & ~m
                        if not rem:
                            return True
                        if rem.bit_count() > maxsize:
                            continue
                        gm2 = child ^ rem
                        cw2 = cw - (T0[gm2 & 255] + T1[(gm2 >> 8) & 255] +
                                    T2[(gm2 >> 16) & 255] + T3[(gm2 >> 24) & 255] + T4[gm2 >> 32])
                        if cw2 > SCALE:
                            continue
                        e3 = (rem & -rem).bit_length() - 1
                        for m2 in elem_masks[e3]:
                            if rem & ~m2 == 0:
                                return True
                memo[unc] = slots
                return False
            if len(lst) > 8:
                filt = []
                for cw, tie, child in lst:
                    for _cw2, _tie2, child2 in filt:
                        if child2 & ~child == 0:
                            break
                    else:
                        filt.append((cw, tie, child))
                lst = filt
            for cw, _tie, child in lst:
                if dfs(child, slots - 1, cw, mode, budget):
                    return True
            memo[unc] = slots
            return False

        for mode, cap in caps:
            try:
                return dfs(full, k, Wroot, mode, [cap])
            except _Restart:
                continue
        return None

    run_mwu(((0.6, 28), (0.3, 25), (0.15, 20), (0.075, 15), (0.04, 12)),
            ub - 2.125)
    wint = [int(v / state[3] * SCALE) for v in state[2]]
    lb = max(lb, -(-sum(wint) // SCALE))
    if lb >= ub:
        return ub
    strengthened = False
    k = lb
    while k < ub:
        caps = ((0, BUDGET), (1, BUDGET)) if not strengthened \
            else ((0, 4 * BUDGET), (1, 4 * BUDGET), (0, 1 << 62))
        result = search(k, caps)
        if result is None:
            # Hard instance: continue MWU for finer weights, then retry.
            # The stronger bound may also rule out this k outright.
            run_mwu(((0.1, 40), (0.05, 30), (0.025, 25)), ub - 1)
            # Use the finer weights even if their bound is not higher:
            # weight quality, not just the bound value, drives pruning.
            state[2] = y[:]
            state[3] = max(sv)
            strengthened = True
            wint = [int(v / state[3] * SCALE) for v in state[2]]
            lb = max(lb, -(-sum(wint) // SCALE))
            if lb >= ub:
                return ub
            if lb > k:
                k = lb
            continue
        if result:
            return k
        k += 1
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
