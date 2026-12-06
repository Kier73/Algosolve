"""Bit-packed GF(2) linear algebra primitives."""
from __future__ import annotations

from typing import Sequence


def gf2_rank(rows: Sequence[int]) -> int:
    """Exact rank over GF(2) for bit-packed row integers."""
    piv: dict[int, int] = {}
    for r in rows:
        x = r
        while x:
            b = x.bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                break
    return len(piv)


def gf2_nullspace(rows: Sequence[int], n: int) -> list[int]:
    """Basis of right nullspace {x in F_2^n : <r, x> = 0 for all r in rows}."""
    rref: list[int] = []
    piv_cols: list[int] = []
    for r in rows:
        x = r
        for row, pc in zip(rref, piv_cols):
            if (x >> pc) & 1:
                x ^= row
        if x:
            pc = (x & -x).bit_length() - 1
            for i in range(len(rref)):
                if (rref[i] >> pc) & 1:
                    rref[i] ^= x
            rref.append(x)
            piv_cols.append(pc)
    piv_set = set(piv_cols)
    basis: list[int] = []
    for c in range(n):
        if c in piv_set:
            continue
        vec = 1 << c
        for row, pc in zip(rref, piv_cols):
            if (row >> c) & 1:
                vec |= (1 << pc)
        basis.append(vec)
    return basis


def gf2_complete_basis(basis: Sequence[int], n: int) -> list[int]:
    """Extend a linearly independent subset of F_2^n to a full basis of dimension n."""
    piv: dict[int, int] = {}
    out = list(basis)
    for v in basis:
        x = v
        while x:
            b = (x & -x).bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                break
    for i in range(n):
        v = 1 << i
        x = v
        while x:
            b = (x & -x).bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                out.append(v)
                break
    return out
