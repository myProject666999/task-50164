#!/usr/bin/env python3
"""Oracle for q4pack half-precision rounding.

Uses exact rational arithmetic (Python ints / Fraction) so it is independent
of any floating-point rounding in the host language.  Given a packed buffer
produced by the C library, it recomputes every expected half value bit for
bit.
"""
import sys, struct

GROUP = 128

def hbits_to_frac(h):
    sign = -1.0 if h & 0x8000 else 1.0
    exp = (h >> 10) & 0x1F
    frac = h & 0x3FF
    if exp == 0x1F:
        return None  # inf/nan handled by caller
    v = frac
    if exp == 0:
        e = -14
    else:
        v |= 0x400
        e = exp - 15
    return sign, v, e  # value = sign * v * 2^e

def frac_to_half(frac_num, frac_den, want_nan_sign=0):
    """Round an exact rational (num/den) to nearest binary16, ties to even.
    Returns 16-bit half. frac_den is a power of two (positive)."""
    from fractions import Fraction
    x = Fraction(frac_num, frac_den)
    if x == 0:
        return 0x8000 if frac_num < 0 else 0
    sign = 0x8000 if x < 0 else 0
    a = abs(x)
    # find exponent e such that 2^e <= a < 2^(e+1)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    # candidate exponent range for half: normal down to subnormal
    # half normal: value = (1024 + m) * 2^(E-15) with 0<=m<1024, E in 1..30
    # subnormal: m * 2^-24, 0<m<1024
    if e < -14:
        # subnormal/precision exponent is -24
        q, r = divmod(a * 2**24, 1)
        q = int(q); r = a * 2**24 - q
        # r is Fraction in [0,1)
        half = Fraction(1, 2)
        if r > half or (r == half and (q & 1)):
            q += 1
        if q >= 1024:
            # rounded up into smallest normal
            return sign | 0x0400
        return sign | q
    if e > 15:
        # too big: overflow to inf
        # but rounding may bring 2^16 down? e>15 means a>=2^16, always inf
        return sign | 0x7C00
    # normal, quantum 2^(e-10)
    shift = 10 - e
    if shift >= 0:
        scaled = a * 2**shift
    else:
        scaled = a / 2**(-shift)
    q = int(scaled)  # floor
    r = scaled - q
    half = Fraction(1, 2)
    if r > half or (r == half and (q & 1)):
        q += 1
    if q >= 2048:  # 2048 = 2^11 -> next binade
        q //= 2
        e += 1
        if e > 15:
            return sign | 0x7C00
        # recompute mantissa exponent
    # q now in [1024, 2047] for normals (with exponent e)
    if q < 1024:
        # shouldn't happen for e>=-14
        return sign | (q)  # treat as subnormal form
    exp = e + 15
    m = q - 1024
    return sign | ((exp) << 10) | m

def main():
    path = sys.argv[1]
    with open(path, 'rb') as f:
        data = f.read()
    rows, cols = map(int, sys.argv[2].split(','))
    bpr = (cols + 1) // 2
    ng = (cols + 128 - 1) // 128
    wsec = rows * bpr
    out = []
    from fractions import Fraction
    for r in range(rows):
        for c in range(cols):
            byte = data[r * bpr + c // 2]
            nib = (byte >> 4) if (c & 1) else (byte & 0xF)
            if nib >= 8: nib -= 16
            h = struct.unpack_from('<H', data, wsec + (r * ng + (c // 128)) * 2)[0]
            if (h & 0x7C00) == 0x7C00:
                # inf or nan * q: IEEE semantics
                if (h & 0x03FF) != 0:
                    out.append(0x7E00)  # NaN (sign preserved below)
                elif q_sign(q := nib) is None:
                    pass
                # handle sign
                if nib == 0 and (h & 0x03FF) == 0:
                    out.append(0x8000 if (h & 0x8000) else 0)
                elif (h & 0x03FF) != 0:
                    out.append(0x7E00 | (h & 0x8000))
                else:
                    out.append(((h & 0x8000) ^ (0x8000 if nib < 0 else 0)) | 0x7C00)
                continue
            if nib == 0:
                out.append(struct.unpack('<H', struct.pack('<e', 0.0))[0] if False else ((h & 0x8000) ^ 0x8000 if nib < 0 else (h & 0x8000 or 0)))
                continue
            sign, v, e = hbits_to_frac(h)
            prod = Fraction(int(sign * v), 1) * Fraction(2) ** e * nib
            out.append(frac_to_half(prod.numerator, prod.denominator))
    print(' '.join(str(x) for x in out))

if __name__ == '__main__':
    main()
