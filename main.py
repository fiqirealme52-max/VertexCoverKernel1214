import os
import sys

BIT = [1 << i for i in range(128)]
BYTE_MASK = [0xFF << (8 * i) for i in range(128)]
BYTE_BIT = [1 << (8 * i) for i in range(128)]
ONES64 = int.from_bytes(b"\x01" * 64, "little")
HIGHS64 = ONES64 << 7
FEFE64 = ONES64 * 0xFE


def alpha_fold(adj0, n):
    """Maximum independent set size: SWAR branch-and-reduce with
    degree<=1 reductions, degree-2 folding, domination check on the
    branch vertex, degree bound + greedy clique-cover bound."""
    full = (1 << n) - 1
    adj = list(adj0)
    deg = list(map(int.bit_count, adj))
    D = int.from_bytes(bytes(deg), "little")
    F = (ONES64 * 0xFF) & ((1 << (8 * n)) - 1)
    P = [0] * n
    for v in range(n):
        s = 0
        m = adj[v]
        while m:
            b = m & -m
            s |= BYTE_BIT[b.bit_length() - 1]
            m ^= b
        P[v] = s
    best = 0
    for msb in (False, True):
        p = full
        c = 0
        while p:
            v = p.bit_length() - 1 if msb else (p & -p).bit_length() - 1
            c += 1
            p &= ~(BIT[v] | adj[v])
        if c > best:
            best = c

    def solve(p, D, F, cur, adj, P, nid):
        nonlocal best
        while True:
            while True:
                y = D & FEFE64
                z = ((y - ONES64) & ~y & HIGHS64) & F
                if not z:
                    break
                v = ((z & -z).bit_length() - 1) // 8
                nb = adj[v] & p
                cur += 1
                if nb:
                    u = (nb & -nb).bit_length() - 1
                    exp = BYTE_MASK[v] | BYTE_MASK[u]
                    D = (D - ((P[v] + P[u]) & F)) & ~exp
                    F &= ~exp
                    p &= ~(BIT[v] | nb)
                else:
                    exp = BYTE_MASK[v]
                    D = (D - (P[v] & F)) & ~exp
                    F &= ~exp
                    p &= ~BIT[v]
                if not p:
                    if cur > best:
                        best = cur
                    return
            db = D.to_bytes(nid, "little")
            if 2 not in db:
                break
            v = db.index(2)
            nb = adj[v] & p
            a = (nb & -nb).bit_length() - 1
            b = (nb ^ BIT[a]).bit_length() - 1
            removed = BIT[v] | nb
            cur += 1
            exp = BYTE_MASK[v] | BYTE_MASK[a] | BYTE_MASK[b]
            s = P[v] + P[a] + P[b]
            if adj[a] >> b & 1:
                D = (D - (s & F)) & ~exp
                F &= ~exp
                p &= ~removed
                if not p:
                    if cur > best:
                        best = cur
                    return
                continue
            w = nid
            nid += 1
            adjw = (adj[a] | adj[b]) & p & ~removed
            pw = (P[a] | P[b]) & F & ~exp
            D = (D - (s & F)) & ~exp
            F &= ~exp
            p &= ~removed
            adj = adj.copy()
            P = P.copy()
            adj.append(adjw)
            P.append(pw)
            bw = BIT[w]
            pbw = BYTE_BIT[w]
            m = adjw
            while m:
                bb = m & -m
                u = bb.bit_length() - 1
                m ^= bb
                adj[u] |= bw
                P[u] |= pbw
            D += pw + (adjw.bit_count() << (8 * w))
            F |= BYTE_MASK[w]
            p |= bw
        pc = p.bit_count()
        if cur + pc <= best:
            return
        maxdeg = max(db)
        if maxdeg == 0:
            if cur + pc > best:
                best = cur + pc
            return
        if cur + pc - ((sum(db) // 2 + maxdeg - 1) // maxdeg) <= best:
            return
        color = 0
        rem = p
        limit = best - cur
        while rem:
            color += 1
            if color > limit:
                break
            avail = rem
            while avail:
                v = avail.bit_length() - 1
                rem ^= BIT[v]
                avail &= adj[v]
        else:
            return
        v = db.index(maxdeg)
        nb = adj[v] & p
        closed_v = (adj[v] | BIT[v]) & p
        m = nb
        dominated = False
        while m:
            bb = m & -m
            u = bb.bit_length() - 1
            m ^= bb
            if ((adj[u] | bb) & p) & ~closed_v == 0:
                dominated = True
                break
        if dominated:
            exp = BYTE_MASK[v]
            solve(p & ~BIT[v], (D - (P[v] & F)) & ~exp, F & ~exp, cur, adj, P, nid)
            return
        b = BIT[v]
        removed = b | nb
        p1 = p & ~removed
        s = 0
        exp = 0
        m = removed
        while m:
            bb = m & -m
            u = bb.bit_length() - 1
            m ^= bb
            s += P[u]
            exp |= BYTE_MASK[u]
        solve(p1, (D - (s & F)) & ~exp, F & ~exp, cur + 1, adj, P, nid)
        if cur + pc - 1 > best:
            exp = BYTE_MASK[v]
            solve(p & ~b, (D - (P[v] & F)) & ~exp, F & ~exp, cur, adj, P, nid)

    solve(full, D, F, 0, adj, P, n)
    return best


def _root_info(adj, hadj, n, full):
    best = 0
    p = full
    c = 0
    while p:
        v = (p & -p).bit_length() - 1
        c += 1
        p &= hadj[v]
    best = c
    p = full
    c = 0
    while p:
        v = p.bit_length() - 1
        c += 1
        p &= hadj[v]
    if c > best:
        best = c
    ordered = []
    col = 0
    rem = full
    app = ordered.append
    while rem:
        col += 1
        avail = rem
        base = col << 6
        while avail:
            v = avail.bit_length() - 1
            app(v | base)
            rem ^= BIT[v]
            avail &= adj[v]
    return best, ordered, col


def _clique_expand(adj, hadj, full, best, ordered, col):
    def expand(depth, ordered, p):
        nonlocal best
        for code in reversed(ordered):
            v = code & 63
            if depth + (code >> 6) <= best:
                return
            newp = p & hadj[v]
            if newp:
                if depth + 1 + newp.bit_count() > best:
                    o2 = []
                    col = 0
                    rem = newp
                    app = o2.append
                    while rem:
                        col += 1
                        avail = rem
                        base = col << 6
                        while avail:
                            w = avail.bit_length() - 1
                            app(w | base)
                            rem ^= BIT[w]
                            avail &= adj[w]
                    if depth + 1 + col > best:
                        expand(depth + 1, o2, newp)
            elif depth + 1 > best:
                best = depth + 1
            p &= ~BIT[v]

    if col > best:
        expand(0, ordered, full)
    return best


def alpha_clique(adj0, n, deg, root=None):
    """alpha(G) = omega(complement): MCS-style max-clique branch and
    bound with greedy clique-cover (coloring of complement) bound.
    Renumbers by degree only when the original labeling's root gap
    is large and renumbering actually improves that gap."""
    full = (1 << n) - 1
    hadj = [full ^ b ^ a for a, b in zip(adj0, BIT)]
    if root is None:
        best, ordered, col = _root_info(adj0, hadj, n, full)
    else:
        best, ordered, col = root
    if col > best + 1 and sum(deg) <= 12 * n and max(deg) - min(deg) >= 4:
        # degree descending: highest label = minimum degree, which the
        # msb-first coloring extracts first
        order = sorted(range(n), key=deg.__getitem__, reverse=True)
        pos = [0] * n
        for i, v in enumerate(order):
            pos[v] = i
        adj = [0] * n
        if sum(deg) <= n * (n - 1) // 2:
            for v in range(n):
                m = adj0[v]
                nm = 0
                while m:
                    b = m & -m
                    nm |= BIT[pos[b.bit_length() - 1]]
                    m ^= b
                adj[pos[v]] = nm
        else:
            for v in range(n):
                m = full ^ BIT[v] ^ adj0[v]
                nm = 0
                while m:
                    b = m & -m
                    nm |= BIT[pos[b.bit_length() - 1]]
                    m ^= b
                adj[pos[v]] = full ^ BIT[pos[v]] ^ nm
        hadj2 = [full ^ b ^ a for a, b in zip(adj, BIT)]
        best2, ordered2, col2 = _root_info(adj, hadj2, n, full)
        if col2 - best2 < col - best:
            return _clique_expand(adj, hadj2, full, best2, ordered2, col2)
    return _clique_expand(adj0, hadj, full, best, ordered, col)


def tau(adj, n):
    if n == 0:
        return 0
    deg = list(map(int.bit_count, adj))
    s = sum(deg)
    if s == 0:
        return 0
    if min(deg) == n - 1:
        return n - 1
    if 2 * s <= 9 * n:  # average degree <= 4.5
        # Cheap clique root bound first: trees/cycles/wheels often
        # close (or nearly close) at the root.
        full = (1 << n) - 1
        hadj = [full ^ b ^ a for a, b in zip(adj, BIT)]
        root = _root_info(adj, hadj, n, full)
        if root[2] - root[0] <= 1:
            return n - _clique_expand(adj, hadj, full, root[0], root[1], root[2])
        # Branch-and-reduce wins when very sparse, or when many
        # low-degree vertices feed its reductions/folding. Regular
        # degree-4 graphs (no low-degree vertices) go to clique.
        low = sum(1 for d in deg if d <= 2)
        if 2 * s <= 7 * n or 4 * low >= n:
            return n - alpha_fold(adj, n)
        return n - alpha_clique(adj, n, deg, root)
    return n - alpha_clique(adj, n, deg)


_INT_TABLE = None


def solve_bytes(data):
    global _INT_TABLE
    if len(data) > 32768:
        # Dict lookup beats int() conversion on large inputs; all
        # values in spec are <= 1560. Fall back if anything exceeds.
        if _INT_TABLE is None:
            _INT_TABLE = {str(i).encode(): i for i in range(1561)}
        try:
            ints = list(map(_INT_TABLE.__getitem__, data.split()))
        except KeyError:
            ints = list(map(int, data.split()))
    else:
        ints = list(map(int, data.split()))
    if not ints:
        return b""
    t = ints[0]
    i = 1
    out = []
    for _ in range(t):
        n = ints[i]
        m = ints[i + 1]
        i += 2
        adj = [0] * n
        loops = 0
        it = iter(ints[i:i + 2 * m])
        i += 2 * m
        for u, v in zip(it, it):
            if u != v:
                adj[u] |= BIT[v]
                adj[v] |= BIT[u]
            else:
                loops |= BIT[u]
        if loops:
            keep = [v for v in range(n) if not loops >> v & 1]
            pos = {v: k for k, v in enumerate(keep)}
            sub = [0] * len(keep)
            for v in keep:
                mm = adj[v] & ~loops
                nm = 0
                while mm:
                    b = mm & -mm
                    nm |= BIT[pos[b.bit_length() - 1]]
                    mm ^= b
                sub[pos[v]] = nm
            out.append(str(loops.bit_count() + tau(sub, len(keep))))
        else:
            out.append(str(tau(adj, n)))
    return ("\n".join(out) + "\n").encode()


def main():
    names = []
    try:
        names = [x for x in os.listdir("/input") if x.endswith(".in")]
    except OSError:
        names = []
    if names:
        names.sort()
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        result = solve_bytes(data)
        try:
            os.makedirs("/output", exist_ok=True)
        except OSError:
            pass
        with open("/output/" + name[:-3] + ".out", "wb") as f:
            f.write(result)
    else:
        data = sys.stdin.buffer.read()
        sys.stdout.buffer.write(solve_bytes(data))


if __name__ == "__main__":
    main()
