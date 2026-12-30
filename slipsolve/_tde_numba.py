"""The inner loops of the triangular dislocation (`slipsolve._tde`), of Okada's rectangle and of the point sources
that stand for distant triangles under a DEM (`slipsolve.topography`), compiled with numba.

The per-triangle constants are computed in `slipsolve._tde` (shared with its numpy code, the reference); these loops
evaluate the same expressions one point at a time, so the two agree to rounding (`tests/test_slip_compiled.py`). One
pass over a point replaces the many temporary arrays of the numpy code and divisions are turned into reciprocals
computed once, which is where the speed comes from. They release the GIL: `slipsolve._threads` runs blocks of
triangles or points side by side.

Every kernel fills or adds to the block `[t0, t1) x [n0, n1)` of its output. `error_model="numpy"` gives IEEE division
(inf and NaN, not exceptions), as the numpy code has.
"""

import math

import numpy as np
from numba import njit

_PI = math.pi


@njit(cache=True, error_model="numpy", inline="always")
def _ang_dis(x, y, z, cos_a, sin_a, nu):
    """`_tde._ang_dis_disp` without the Burgers vector: the nine coefficients of (bx, by, bz) in (u, v, w)."""
    eta = y * cos_a - z * sin_a
    zeta = y * sin_a + z * cos_a
    r = np.sqrt(x * x + y * y + z * z)
    if zeta > r:                                      # keep the logarithms real (NaN stays NaN)
        zeta = r
    if z > r:
        z = r
    k = 1.0 / (8.0 * _PI * (1.0 - nu))
    ir = 1.0 / r
    irz = 1.0 / (r - z)
    irzeta = 1.0 / (r - zeta)
    lzeta = np.log(r - zeta)
    lz = np.log(r - z)
    c2 = 1 - 2 * nu
    ir_irzeta = ir * irzeta
    ir_irz = ir * irz

    ux = k * (x * y * ir_irz - x * eta * ir_irzeta)
    vx = k * (eta * sin_a * irzeta - y * eta * ir_irzeta + y * y * ir_irz + c2 * (cos_a * lzeta - lz))
    wx = k * (eta * cos_a * irzeta - y * ir - eta * z * ir_irzeta - c2 * sin_a * lzeta)

    uy = k * (x * x * cos_a * ir_irzeta - x * x * ir_irz - c2 * (cos_a * lzeta - lz))
    vy = x * k * (y * cos_a * ir_irzeta - sin_a * cos_a * irzeta - y * ir_irz)
    wy = x * k * (z * cos_a * ir_irzeta - cos_a * cos_a * irzeta + ir)

    uz = sin_a * k * (c2 * lzeta - x * x * ir_irzeta)
    vz = x * sin_a * k * (sin_a * irzeta - y * ir_irzeta)
    wz = x * sin_a * k * (cos_a * irzeta - z * ir_irzeta)
    return ux, vx, wx, uy, vy, wy, uz, vz, wz


@njit(cache=True, error_model="numpy")
def _ang_fsc(y1, y2, y3, sin_b, cos_b, cot_b, tan_half, nu, a):
    """`_tde._ang_dis_disp_fsc` without the Burgers vector: the nine coefficients of (b1, b2, b3) in (v1, v2, v3)."""
    y3b = y3 + 2.0 * a
    z1b = y1 * cos_b + y3b * sin_b
    z3b = -y1 * sin_b + y3b * cos_b
    rb = np.sqrt(y1 * y1 + y2 * y2 + y3b * y3b)
    fib = 2.0 * np.arctan(-y2 / (-(rb + y3b) / tan_half + y1))
    ry = rb + y3b
    rz = rb + z3b

    k = 1.0 / (4.0 * _PI * (1.0 - nu))
    c1 = 1 - nu
    c2 = 1 - 2 * nu
    iry = 1.0 / ry
    irz = 1.0 / rz
    irb = 1.0 / rb
    icb = 1.0 / cos_b
    arb = a * irb                                     # a / rb
    arb2 = arb * irb                                  # a / rb^2
    arb3 = arb2 * irb                                 # a / rb^3
    ya = y3b - a
    cab = cos_b + arb
    ct2 = cot_b * cot_b
    lry = np.log(ry)
    lrz = np.log(rz)
    rcy = rb * cos_b + y3b
    rsy = rb * sin_b - y1
    y1ry = y1 * iry
    y2ry = y2 * iry
    ya_rbry = y2 * ya * irb * iry                     # y2 (y3b - a) / (rb ry)
    ya_rbrz = y2 * ya * irb * irz                     # y2 (y3b - a) / (rb rz)

    v1cb1 = k * (
        -2 * c1 * c2 * fib * ct2
        + c2 * y2ry * ((c2 - arb) * cot_b - y1ry * (nu + arb))
        + c2 * y2 * cos_b * cot_b * irz * cab
        + arb3 * y2 * ya * cot_b
        + ya_rbry * (-c2 * cot_b + y1ry * (2 * nu + arb) + y1 * arb2)
        + ya_rbrz * (cos_b * irz * (rcy * (c2 * cos_b - arb) * cot_b + 2 * c1 * rsy * cos_b)
                     - arb2 * y3b * cos_b * cot_b))

    v2cb1 = k * (
        c2 * ((2 * c1 * ct2 - nu) * lry - (2 * c1 * ct2 + 1 - 2 * nu) * cos_b * lrz)
        - c2 * iry * (y1 * cot_b * (c2 - arb) + nu * y3b - a + y2 * y2 * iry * (nu + arb))
        - c2 * z1b * cot_b * irz * cab
        - arb3 * y1 * ya * cot_b
        + ya * iry * (-2 * nu + irb * (c2 * y1 * cot_b - a) + y2 * y2 * irb * iry * (2 * nu + arb) + arb3 * y2 * y2)
        + ya * irz * (cos_b * cos_b - irb * (c2 * z1b * cot_b + a * cos_b) + arb3 * y3b * z1b * cot_b
                      - irb * irz * (y2 * y2 * cos_b * cos_b - arb * z1b * cot_b * rcy)))

    v3cb1 = k * (
        2 * c1 * (c2 * fib * cot_b + y2ry * (2 * nu + arb) - y2 * cos_b * irz * cab)
        + y2 * ya * irb * (2 * nu * iry + arb2)
        + ya_rbrz * cos_b * (c2 - rcy * irz * cab - arb2 * y3b))

    v1cb2 = k * (
        c2 * ((2 * c1 * ct2 + nu) * lry - (2 * c1 * ct2 + 1) * cos_b * lrz)
        + c2 * iry * (-c2 * y1 * cot_b + nu * y3b - a + arb * y1 * cot_b + y1 * y1 * iry * (nu + arb))
        - c2 * cot_b * irz * (z1b * cos_b - a * rsy * irb * icb)
        - arb3 * y1 * ya * cot_b
        + ya * iry * (2 * nu + irb * (c2 * y1 * cot_b + a) - y1 * y1 * irb * iry * (2 * nu + arb) - arb3 * y1 * y1)
        + ya * cot_b * irz * (-cos_b * sin_b + arb3 * y1 * y3b * icb
                              + rsy * irb * (2 * c1 * cos_b - rcy * irz * (1 + arb * icb))))

    v2cb2 = k * (
        2 * c1 * c2 * fib * ct2
        + c2 * y2ry * (-(c2 - arb) * cot_b + y1ry * (nu + arb))
        - c2 * y2 * cot_b * irz * (1 + arb * icb)
        - arb3 * y2 * ya * cot_b
        + ya_rbry * (c2 * cot_b - 2 * nu * y1ry - a * y1 * irb * (irb + iry))
        + ya_rbrz * cot_b * (-2 * c1 * cos_b + rcy * irz * (1 + arb * icb) + arb2 * y3b * icb))

    v3cb2 = k * (
        -2 * c1 * c2 * cot_b * (lry - cos_b * lrz)
        - 2 * c1 * y1ry * (2 * nu + arb)
        + 2 * c1 * z1b * irz * cab
        + ya * irb * (c2 * cot_b - 2 * nu * y1ry - arb2 * y1)
        - ya * irz * (cos_b * sin_b + rcy * cot_b * irb * (2 * c1 * cos_b - rcy * irz)
                      + arb * (sin_b - y3b * z1b * irb * irb - z1b * rcy * irb * irz)))

    v1cb3 = k * (
        c2 * (y2ry * (1 + arb) - y2 * cos_b * irz * cab)
        - y2 * ya * irb * (arb2 + iry)
        + ya_rbrz * cos_b * (rcy * irz * cab + arb2 * y3b))

    v2cb3 = k * (
        c2 * (-sin_b * lrz - y1ry * (1 + arb) + z1b * irz * cab)
        + y1 * ya * irb * (arb2 + iry)
        - ya * irz * (sin_b * (cos_b - arb) + z1b * irb * (1 + arb2 * y3b)
                      - irb * irz * (y2 * y2 * cos_b * sin_b - arb * z1b * rcy)))

    v3cb3 = k * (
        2 * c1 * fib + 2 * c1 * (y2 * sin_b * irz * cab)
        + ya_rbrz * sin_b * (1 + rcy * irz * cab + arb2 * y3b))

    return v1cb1, v2cb1, v3cb1, v1cb2, v2cb2, v3cb2, v1cb3, v2cb3, v3cb3


@njit(cache=True, error_model="numpy", nogil=True)
def add_fs(x, y, z, p2, frame, vertex, side, cos_a, sin_a, nu, t0, t1, n0, n1, out):
    """Add the full-space field of unit strike-, dip- and tensile slip (`_tde._disp_fs_many`) to `out`
    `(n_tri, 3 slips, 3 ENU, npts)`.

    `x, y, z` are `(1, npts)`, or `(n_tri, npts)` for each triangle's own points. `frame` `(n_tri, 3, 3)` has rows
    normal, strike and dip; `vertex`, `side` `(n_tri, 3 angles, 3)` and `cos_a`, `sin_a` `(n_tri, 3)` describe the
    three angular dislocations at the vertices, in the triangle's frame.
    """
    acc = np.zeros((3, 3))                            # (slip, component) in the triangle's frame
    for t in range(t0, t1):
        row = t if x.shape[0] > 1 else 0
        nu_t = nu[t]
        f00, f01, f02 = frame[t, 0, 0], frame[t, 0, 1], frame[t, 0, 2]
        f10, f11, f12 = frame[t, 1, 0], frame[t, 1, 1], frame[t, 1, 2]
        f20, f21, f22 = frame[t, 2, 0], frame[t, 2, 1], frame[t, 2, 2]
        # the vertices in the frame: q1 = vertex[0], q2 = the origin, q3 = vertex[2]
        q1y, q1z = vertex[t, 0, 1], vertex[t, 0, 2]
        q3y, q3z = vertex[t, 2, 1], vertex[t, 2, 2]
        det = (0.0 - q3z) * (q1y - q3y) + (q3y - 0.0) * (q1z - q3z)
        for n in range(n0, n1):
            rx = x[row, n] - p2[t, 0]
            ry = y[row, n] - p2[t, 1]
            rz = z[row, n] - p2[t, 2]
            xt = f00 * rx + f01 * ry + f02 * rz
            yt = f10 * rx + f11 * ry + f12 * rz
            zt = f20 * rx + f21 * ry + f22 * rz
            # which artefact-free configuration (`_tde._trimodefinder_many`, in the triangle's plane)
            a = ((0.0 - q3z) * (yt - q3y) + (q3y - 0.0) * (zt - q3z)) / det
            b = ((q3z - q1z) * (yt - q3y) + (q1y - q3y) * (zt - q3z)) / det
            c = 1.0 - a - b
            mode = 1
            if (a <= 0 and b > c and c > a) or (b <= 0 and c > a and a > b) or (c <= 0 and a > b and b > c):
                mode = -1
            if (a == 0 and b >= 0 and c >= 0) or (a >= 0 and b == 0 and c >= 0) or (a >= 0 and b >= 0 and c == 0):
                mode = 0
            if mode == 0 and xt != 0:
                mode = 1
            sign = -1.0 if mode == -1 else 1.0

            acc[:, :] = 0.0
            for corner in range(3):
                flip = -1.0 if corner == 0 else 1.0
                sy = flip * sign * side[t, corner, 1]
                sz = flip * sign * side[t, corner, 2]
                dy = yt - vertex[t, corner, 1]
                dz = zt - vertex[t, corner, 2]
                y1 = sz * dy - sy * dz
                z1 = sy * dy + sz * dz
                ux, vx, wx, uy, vy, wy, uz, vz, wz = _ang_dis(xt, y1, z1, cos_a[t, corner], sin_a[t, corner], nu_t)
                for slip in range(3):                 # strike, dip, tensile
                    bx = 1.0 if slip == 2 else 0.0
                    by = sz if slip == 0 else (-sy if slip == 1 else 0.0)
                    bz = sy if slip == 0 else (sz if slip == 1 else 0.0)
                    uu = bx * ux + by * uy + bz * uz
                    v0 = bx * vx + by * vy + bz * vz
                    w0 = bx * wx + by * wy + bz * wz
                    acc[slip, 0] += uu
                    acc[slip, 1] += sz * v0 + sy * w0
                    acc[slip, 2] += -sy * v0 + sz * w0

            # the Burgers function: the solid angle the triangle subtends
            ax, ay, az = -xt, q1y - yt, q1z - zt
            bx_, by_, bz_ = -xt, -yt, -zt
            cx, cy, cz = -xt, q3y - yt, q3z - zt
            na = np.sqrt(ax * ax + ay * ay + az * az)
            nb = np.sqrt(bx_ * bx_ + by_ * by_ + bz_ * bz_)
            nc = np.sqrt(cx * cx + cy * cy + cz * cz)
            fi_n = (ax * (by_ * cz - bz_ * cy) - ay * (bx_ * cz - bz_ * cx) + az * (bx_ * cy - by_ * cx))
            fi_d = (na * nb * nc + (ax * bx_ + ay * by_ + az * bz_) * nc + (ax * cx + ay * cy + az * cz) * nb
                    + (bx_ * cx + by_ * cy + bz_ * cz) * na)
            if fi_n == 0:
                fi_n = -0.0
            fi = -2.0 * np.arctan2(fi_n, fi_d) / (4.0 * _PI)
            acc[2, 0] += fi                           # tensile slip is along the frame's x
            acc[0, 1] += fi                           # strike slip along its y
            acc[1, 2] += fi                           # dip slip along its z
            if mode == 0:                             # on a side of the triangle
                acc[:, :] = np.nan

            for slip in range(3):
                u, v, w = acc[slip, 0], acc[slip, 1], acc[slip, 2]
                out[t, slip, 0, n] += f00 * u + f10 * v + f20 * w
                out[t, slip, 1, n] += f01 * u + f11 * v + f21 * w
                out[t, slip, 2, n] += f02 * u + f12 * v + f22 * w


@njit(cache=True, error_model="numpy", nogil=True)
def add_har(x, y, z, vertical, c, s, horizontal, side_z, pa, pb_z, burgers, beta, trig, nu, t0, t1, n0, n1, out):
    """Add the free-surface (harmonic) field (`_tde._disp_har_func_many`) to `out` `(n_tri, 3 slips, 3 ENU, npts)`.

    Per side `(n_tri, 3)`: `vertical` sides contribute nothing; `c, s` its horizontal direction, `horizontal` and
    `side_z` its extent, `beta` its angle to the vertical; `pa` `(n_tri, 3, 3)` its first end, `pb_z` its second end's
    height; `burgers` `(n_tri, 3, 3 slips, 3)` the Burgers vectors in the side's frame. `trig` `(n_tri, 3, 2, 4)` is
    `(sin, cos, cot, tan(angle / 2))` of the two angle configurations.
    """
    acc = np.zeros((3, 3))                            # (slip, component) in east, north, up
    for t in range(t0, t1):
        nu_t = nu[t]
        for n in range(n0, n1):
            px, py, pz = x[n], y[n], z[n]
            acc[:, :] = 0.0
            for k in range(3):
                if vertical[t, k]:
                    continue
                rx = px - pa[t, k, 0]
                ry = py - pa[t, k, 1]
                rz = pz - pa[t, k, 2]
                ck, sk = c[t, k], s[t, k]
                y1a = ck * rx + sk * ry
                y2a = sk * rx - ck * ry
                y3a = -rz
                option = 0 if beta[t, k] * y1a >= 0 else 1
                sin_b, cos_b = trig[t, k, option, 0], trig[t, k, option, 1]
                cot_b, tan_half = trig[t, k, option, 2], trig[t, k, option, 3]
                va = _ang_fsc(y1a, y2a, y3a, sin_b, cos_b, cot_b, tan_half, nu_t, -pa[t, k, 2])
                vb = _ang_fsc(y1a - horizontal[t, k], y2a, y3a + side_z[t, k], sin_b, cos_b, cot_b, tan_half,
                              nu_t, -pb_z[t, k])
                for slip in range(3):
                    b1, b2, b3 = burgers[t, k, slip, 0], burgers[t, k, slip, 1], burgers[t, k, slip, 2]
                    d1 = (b1 * vb[0] + b2 * vb[3] + b3 * vb[6]) - (b1 * va[0] + b2 * va[3] + b3 * va[6])
                    d2 = (b1 * vb[1] + b2 * vb[4] + b3 * vb[7]) - (b1 * va[1] + b2 * va[4] + b3 * va[7])
                    d3 = (b1 * vb[2] + b2 * vb[5] + b3 * vb[8]) - (b1 * va[2] + b2 * va[5] + b3 * va[8])
                    acc[slip, 0] += ck * d1 + sk * d2
                    acc[slip, 1] += sk * d1 - ck * d2
                    acc[slip, 2] += -d3
            for slip in range(3):
                for comp in range(3):
                    out[t, slip, comp, n] += acc[slip, comp]


@njit(cache=True, error_model="numpy", nogil=True)
def okada_corners(x, y, length, width, depth, sin_d, cos_d, safe_cos, vertical, f, out):
    """`rectangle.okada_surface`'s Chinnery sum, element by element over flat arrays; `out` is `(3, 3, size)`."""
    tiny = 1e-9
    half = -1.0 / (2.0 * _PI)
    for i in range(x.size):
        sd, cd, sc, vert = sin_d[i], cos_d[i], safe_cos[i], vertical[i]
        p = y[i] * cd + depth[i] * sd
        q = y[i] * sd - depth[i] * cd
        for slip in range(3):
            for comp in range(3):
                out[slip, comp, i] = 0.0
        for corner in range(4):
            xi = x[i] if corner < 2 else x[i] - length[i]
            eta = p if corner % 2 == 0 else p - width[i]
            sign = 1.0 if corner == 0 or corner == 3 else -1.0
            r = np.sqrt(xi * xi + eta * eta + q * q)
            if r < tiny:
                r = tiny
            y_t = eta * cd + q * sd
            d_t = eta * sd - q * cd
            r_eta = r + eta
            if abs(r_eta) < tiny:
                r_eta = tiny
            r_xi = r + xi
            if abs(r_xi) < tiny:
                r_xi = tiny
            r_dt = r + d_t
            if abs(r_dt) < tiny:
                r_dt = tiny
            theta = 0.0 if abs(q) < tiny else np.arctan(xi * eta / (q * r))
            log_r_eta = np.log(r_eta)
            if vert:
                i5 = -f * xi * sd / r_dt
                i4 = -f * q / r_dt
                i3 = f / 2.0 * (eta / r_dt + y_t * q / (r_dt * r_dt) - log_r_eta)
                i1 = -f / 2.0 * xi * q / (r_dt * r_dt)
            else:
                log_r_dt = np.log(r_dt)
                big = np.sqrt(xi * xi + q * q)
                if abs(xi) < tiny:
                    i5 = 0.0
                else:
                    i5 = f * 2.0 / sc * np.arctan((eta * (big + q * cd) + big * (r + big) * sd) / (xi * (r + big) * sc))
                i4 = f / sc * (log_r_dt - sd * log_r_eta)
                i3 = f * (y_t / (sc * r_dt) - log_r_eta) + sd / sc * i4
                i1 = f * (-xi / (sc * r_dt)) - sd / sc * i5
            i2 = -f * log_r_eta - i3

            a = q / (r * r_eta)
            b = q / (r * r_xi)
            c = sign * half
            qr = q / r
            out[0, 0, i] += c * (xi * a + theta + i1 * sd)
            out[0, 1, i] += c * (y_t * a + q * cd / r_eta + i2 * sd)
            out[0, 2, i] += c * (d_t * a + q * sd / r_eta + i4 * sd)
            out[1, 0, i] += c * (qr - i3 * sd * cd)
            out[1, 1, i] += c * (y_t * b + cd * theta - i1 * sd * cd)
            out[1, 2, i] += c * (d_t * b + sd * theta - i5 * sd * cd)
            out[2, 0, i] += -c * (q * a - i3 * sd * sd)
            out[2, 1, i] += -c * (-d_t * b - sd * (xi * a - theta) - i1 * sd * sd)
            out[2, 2, i] += -c * (y_t * b + cd * (xi * a - theta) - i5 * sd * sd)


@njit(cache=True, error_model="numpy", inline="always")
def _point_mode(gx, gy, gz, inv2, inv3, gn, nx, ny, nz, mxx, mxy, mxz, myy, myz, mzz, onx, ony, onz, a1, a2, a4):
    """Traction and displacement of one point moment tensor in one direction `g` (`topography._point_fields`)."""
    mgx = mxx * gx + mxy * gy + mxz * gz
    mgy = mxy * gx + myy * gy + myz * gz
    mgz = mxz * gx + myz * gy + mzz * gz
    m = mgx * gx + mgy * gy + mgz * gz
    trace = mxx + myy + mzz
    excess = 3.0 * m - trace
    along_normal = a1 * excess
    along_mg = a2 * gn
    along_g = (6.0 * trace - 30.0 * m) * gn + a2 * (onx * gx + ony * gy + onz * gz)
    return ((a4 * onx + along_normal * nx + along_mg * mgx + along_g * gx) * inv3,
            (a4 * ony + along_normal * ny + along_mg * mgy + along_g * gy) * inv3,
            (a4 * onz + along_normal * nz + along_mg * mgz + along_g * gz) * inv3,
            (a1 * mgx + excess * gx) * inv2,
            (a1 * mgy + excess * gy) * inv2,
            (a1 * mgz + excess * gz) * inv2)


@njit(cache=True, error_model="numpy", nogil=True)
def point_fields(receivers, normals, points, moment, a1, a2, a4, r0, r1, s0, s1, traction, displacement):
    """`topography._point_fields` for receivers `[r0, r1)` and sources `[s0, s1)`, into `traction` and `displacement`
    `(3 components, n_r, 3 modes, n_s)`. `points` `(n_s, 3, 3)` are each source's quadrature points and `moment`
    `(n_s, 3 modes, 6)` its moment per point: xx, xy, xz, yy, yz, zz."""
    for r in range(r0, r1):
        x, y, z = receivers[r, 0], receivers[r, 1], receivers[r, 2]
        nx, ny, nz = normals[r, 0], normals[r, 1], normals[r, 2]
        for s in range(s0, s1):
            ax, ay, az = x - points[s, 0, 0], y - points[s, 0, 1], z - points[s, 0, 2]
            bx, by, bz = x - points[s, 1, 0], y - points[s, 1, 1], z - points[s, 1, 2]
            cx, cy, cz = x - points[s, 2, 0], y - points[s, 2, 1], z - points[s, 2, 2]
            a_2, b_2, c_2 = 1.0 / (ax * ax + ay * ay + az * az), 1.0 / (bx * bx + by * by + bz * bz), \
                1.0 / (cx * cx + cy * cy + cz * cz)
            a_1, b_1, c_1 = np.sqrt(a_2), np.sqrt(b_2), np.sqrt(c_2)
            ax, ay, az = ax * a_1, ay * a_1, az * a_1
            bx, by, bz = bx * b_1, by * b_1, bz * b_1
            cx, cy, cz = cx * c_1, cy * c_1, cz * c_1
            a_3, b_3, c_3 = a_2 * a_1, b_2 * b_1, c_2 * c_1
            a_n, b_n, c_n = ax * nx + ay * ny + az * nz, bx * nx + by * ny + bz * nz, cx * nx + cy * ny + cz * nz
            for mode in range(3):
                mxx, mxy, mxz = moment[s, mode, 0], moment[s, mode, 1], moment[s, mode, 2]
                myy, myz, mzz = moment[s, mode, 3], moment[s, mode, 4], moment[s, mode, 5]
                onx = mxx * nx + mxy * ny + mxz * nz
                ony = mxy * nx + myy * ny + myz * nz
                onz = mxz * nx + myz * ny + mzz * nz
                first = _point_mode(ax, ay, az, a_2, a_3, a_n, nx, ny, nz, mxx, mxy, mxz, myy, myz, mzz,
                                    onx, ony, onz, a1, a2, a4)
                second = _point_mode(bx, by, bz, b_2, b_3, b_n, nx, ny, nz, mxx, mxy, mxz, myy, myz, mzz,
                                     onx, ony, onz, a1, a2, a4)
                third = _point_mode(cx, cy, cz, c_2, c_3, c_n, nx, ny, nz, mxx, mxy, mxz, myy, myz, mzz,
                                    onx, ony, onz, a1, a2, a4)
                traction[0, r, mode, s] = first[0] + second[0] + third[0]
                traction[1, r, mode, s] = first[1] + second[1] + third[1]
                traction[2, r, mode, s] = first[2] + second[2] + third[2]
                displacement[0, r, mode, s] = first[3] + second[3] + third[3]
                displacement[1, r, mode, s] = first[4] + second[4] + third[4]
                displacement[2, r, mode, s] = first[5] + second[5] + third[5]
