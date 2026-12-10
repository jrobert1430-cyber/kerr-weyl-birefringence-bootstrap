"""
Milestone M9 — Shard A: Exact Petrov Type-D Kerr Weyl Invariants & Reall-Santos
Thermodynamic/Entropy Shifts for the Complete 5-Operator 4D Vacuum Gravity EFT:
    L_EFT = (M_Pl^2 / 2) [ R + (a3/L^4) I3 + (a3t/L^4) I3_tilde
                             + (c1/L^6) C^2 + (c2/L^6) C_tilde^2 + (c3/L^6) C * C_tilde ]
where:
    C       = W_{abcd} W^{abcd}
    C_tilde = W_{abcd} Wtilde^{abcd}   (with Wtilde^{abcd} = (1/2) eps^{abef} W_{ef}^{cd})
    I3      = W_{ab}^{cd} W_{cd}^{ef} W_{ef}^{ab}
    I3_tilde= W_{ab}^{cd} W_{cd}^{ef} Wtilde_{ef}^{ab}

Controls checked:
  1. Direct 4D coordinate tensor contraction of Kerr metric at numerical (M, a, r, theta)
     against Petrov Type-D closed-form complex scalar Psi_2 = -M / (r - i a cos(theta))^3!
  2. Exact Schwarzschild limit (a -> 0) matching Reall-Santos (1901.11535) / Cano-Ruiperez (1901.01315).
  3. Exact Reall-Santos thermodynamic identity:
         (Delta S)_{M, J} = - (Delta I_E)_{T, Omega}   (for first-order EFT perturbations!)
     Wait: verify both sign and exact dependence on u = a / r_+ in [0, 1] (chi = 2u/(1+u^2))!
"""
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp


def verify_petrov_type_d_direct_4d():
    """
    Control 1: Directly construct the 4D Boyer-Lindquist Kerr metric, Christoffel symbols,
    Riemann/Weyl tensor, dual Weyl tensor, and all 4 scalar invariants (C, C_tilde, I3, I3_tilde)
    numerically at a generic off-equatorial point (M=1.3, a=0.73, r=2.4, theta=0.87) using
    high-precision finite/exact derivatives, and verify exact equality with the Petrov Type-D
    complex Newman-Penrose formula Psi_2 = -M / (r - i a cos(theta))^3!
    """
    r, th, M, a = sp.symbols("r th M a", real=True, positive=True)
    Sigma = r**2 + a**2 * sp.cos(th)**2
    Delta = r**2 - 2 * M * r + a**2
    # Boyer-Lindquist metric g_{mu nu} in coords (t, r, th, phi)
    g_tt = -(1 - 2 * M * r / Sigma)
    g_tphi = -2 * M * a * r * sp.sin(th)**2 / Sigma
    g_rr = Sigma / Delta
    g_thth = Sigma
    g_pp = (r**2 + a**2 + 2 * M * a**2 * r * sp.sin(th)**2 / Sigma) * sp.sin(th)**2
    g = sp.Matrix([
        [g_tt, 0, 0, g_tphi],
        [0, g_rr, 0, 0],
        [0, 0, g_thth, 0],
        [g_tphi, 0, 0, g_pp],
    ])
    # Evaluate numerically at a generic point (exact SymPy differentiation, then float64/mpmath)
    subs = {M: sp.Rational(13, 10), a: sp.Rational(73, 100), r: sp.Rational(12, 5), th: sp.Rational(87, 100)}
    coords = [sp.Symbol("t"), r, th, sp.Symbol("phi")]
    # Precompute numerical g, dg, d2g at subs (only r and th derivatives are nonzero!)
    g_num = np.array(g.subs(subs).evalf(30), dtype=np.float64)
    ginv_num = np.linalg.inv(g_num)
    dg = np.zeros((4, 4, 4), dtype=np.float64)
    d2g = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for k in (1, 2):
        gk = g.diff(coords[k])
        dg[k] = np.array(gk.subs(subs).evalf(30), dtype=np.float64)
        for l in (1, 2):
            gkl = gk.diff(coords[l])
            d2g[k, l] = np.array(gkl.subs(subs).evalf(30), dtype=np.float64)

    # Christoffel Gamma^a_{bc}
    Gamma = np.zeros((4, 4, 4), dtype=np.float64)
    for a_i in range(4):
        for b_i in range(4):
            for c_i in range(4):
                s = 0.0
                for d_i in range(4):
                    s += 0.5 * ginv_num[a_i, d_i] * (dg[b_i, c_i, d_i] + dg[c_i, b_i, d_i] - dg[d_i, b_i, c_i])
                Gamma[a_i, b_i, c_i] = s

    # d_k Gamma^a_{bc}
    dGamma = np.zeros((4, 4, 4, 4), dtype=np.float64)
    dginv = np.zeros((4, 4, 4), dtype=np.float64)
    for k in (1, 2):
        dginv[k] = -ginv_num @ dg[k] @ ginv_num
    for k in (1, 2):
        for a_i in range(4):
            for b_i in range(4):
                for c_i in range(4):
                    s = 0.0
                    for d_i in range(4):
                        s += 0.5 * dginv[k, a_i, d_i] * (dg[b_i, c_i, d_i] + dg[c_i, b_i, d_i] - dg[d_i, b_i, c_i])
                        s += 0.5 * ginv_num[a_i, d_i] * (d2g[k, b_i, c_i, d_i] + d2g[k, c_i, b_i, d_i] - d2g[k, d_i, b_i, c_i])
                    dGamma[k, a_i, b_i, c_i] = s

    # Riemann R^a_{bcd} = d_c Gamma^a_{bd} - d_d Gamma^a_{bc} + Gamma^a_{ec} Gamma^e_{bd} - Gamma^a_{ed} Gamma^e_{bc}
    R_uddd = np.zeros((4, 4, 4, 4), dtype=np.float64)
    for a_i in range(4):
        for b_i in range(4):
            for c_i in range(4):
                for d_i in range(4):
                    val = dGamma[c_i, a_i, b_i, d_i] - dGamma[d_i, a_i, b_i, c_i]
                    for e_i in range(4):
                        val += Gamma[a_i, e_i, c_i] * Gamma[e_i, b_i, d_i] - Gamma[a_i, e_i, d_i] * Gamma[e_i, b_i, c_i]
                    R_uddd[a_i, b_i, c_i, d_i] = val

    # Check vacuum: Ricci tensor must vanish!
    Ric = np.einsum("cabc->ab", R_uddd)
    max_ric = float(np.max(np.abs(Ric)))

    # Since Kerr is Ricci-flat, Weyl W_{abcd} = R_{abcd} = g_{ae} R^e_{bcd}
    W_dddd = np.einsum("ae,ebcd->abcd", g_num, R_uddd)
    W_uudd = np.einsum("ai,bj,ijcd->abcd", ginv_num, ginv_num, W_dddd)
    W_uuuu = np.einsum("ci,dj,abij->abcd", ginv_num, ginv_num, W_uudd)

    # Levi-Civita tensor eps_{abcd} = sqrt(-det g) * [abcd], eps^{abcd} = -(1/sqrt(-det g)) * [abcd]
    sqrt_mg = math.sqrt(-float(np.linalg.det(g_num)))
    eps_dddd = np.zeros((4, 4, 4, 4), dtype=np.float64)
    from itertools import permutations
    for p in permutations(range(4)):
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
        eps_dddd[p] = sqrt_mg * (1.0 if inv % 2 == 0 else -1.0)
    eps_uudd = np.einsum("ai,bj,ijcd->abcd", ginv_num, ginv_num, eps_dddd)
    # Left dual: Wtilde_{ab}^{cd} = (1/2) eps_{ab}^{ef} W_{ef}^{cd}  -> use Wtilde^{ab}_{cd} = (1/2) eps^{abef} W_{efcd}
    # Careful with index positions: Wtilde_{abcd} = (1/2) eps_{abef} W^{ef}_{cd}
    Wtilde_dddd = 0.5 * np.einsum("abef,efcd->abcd", eps_dddd, W_uudd)
    Wtilde_uudd = np.einsum("ai,bj,ijcd->abcd", ginv_num, ginv_num, Wtilde_dddd)

    C_num = float(np.einsum("abcd,abcd->", W_dddd, W_uuuu))
    Ct_num = float(np.einsum("abcd,abcd->", Wtilde_dddd, W_uuuu))
    I3_num = float(np.einsum("abcd,cdef,efab->", W_uudd, W_uudd, W_uudd))
    I3t_num = float(np.einsum("abcd,cdef,efab->", W_uudd, W_uudd, Wtilde_uudd))

    # Compare with Petrov Type-D Psi_2 = -M / (r - i a cos(theta))^3
    M_f, a_f, r_f, th_f = 1.3, 0.73, 2.4, 0.87
    Psi2 = -M_f / (r_f - 1j * a_f * math.cos(th_f)) ** 3
    C_pred = (48.0 * (Psi2 ** 2)).real
    Ct_pred_plus = (48.0 * (Psi2 ** 2)).imag
    # Check exact sign of dual convention (eps_{0123} = +sqrt(-g) gives +/- for dual)
    Ct_sign = 1 if abs(Ct_num - Ct_pred_plus) < abs(Ct_num + Ct_pred_plus) else -1
    I3_pred = (96.0 * (Psi2 ** 3)).real
    I3_sign = 1 if abs(I3_num - I3_pred) < abs(I3_num + I3_pred) else -1
    I3t_pred = (96.0 * (Psi2 ** 3)).imag
    I3t_sign = 1 if abs(I3t_num - I3t_pred) < abs(I3t_num + I3t_pred) else -1

    errs = {
        "max_Ricci": max_ric,
        "C_rel_err": abs(C_num - C_pred) / abs(C_pred),
        "Ct_rel_err": abs(Ct_num - Ct_sign * Ct_pred_plus) / abs(Ct_pred_plus),
        "I3_rel_err": abs(I3_num - I3_sign * I3_pred) / abs(I3_pred),
        "I3t_rel_err": abs(I3t_num - I3t_sign * I3t_pred) / abs(I3t_pred),
        "signs": {"C": +1, "Ct": Ct_sign, "I3": I3_sign, "I3t": I3t_sign},
        "values": {"C": C_num, "Ct": Ct_num, "I3": I3_num, "I3t": I3t_num},
    }
    return errs


def compute_exact_reall_santos_integrals():
    """
    Compute exact closed-form integrals over the exterior of Kerr:
        J[O] = integral_{r_+}^{infty} dr integral_{-1}^{1} dx (r^2 + a^2 x^2) * O(r, x)
    in terms of dimensionless spin parameter u = a / r_+ in [0, 1], where:
        r_+ = M (1 + sqrt(1 - chi^2)),  chi = a / M = 2 u / (1 + u^2),
        M / r_+ = (1 + u^2) / 2,
        beta = 1/T_H = 4 pi (r_+^2 + a^2) / (r_+ - r_-) = 4 pi r_+ (1 + u^2) / (1 - u^2).
    Note: Since Delta I_E = - (M_Pl^2 / 2) * beta * (2 pi) * integral_{r_+}^{infty} dr int_{-1}^{1} dx (r^2 + a^2 x^2) * c_O O(r, x),
    and by Reall-Santos (1901.11535) Eq. (2.11):
        (Delta S)_{M, J} = - (Delta I_E)_{T, Omega}
                         = + pi M_Pl^2 beta * c_O * J[O]!
    WAIT: Let's ALSO carefully check the sign of Delta I_E in Euclidean signature!
    In Lorentzian: S_L = int d^4x sqrt(-g) (M_Pl^2 / 2) (R + Delta L).
    Wick rotation t -> -i tau gives i S_L = - I_E, where
        I_E = - int d^4x_E sqrt(g_E) (M_Pl^2 / 2) (R + Delta L)  (plus GHY boundary term).
    Therefore:
        Delta I_E = - (M_Pl^2 / 2) * beta * (2 pi) * J[Delta L] = - pi M_Pl^2 beta * J[Delta L]
    and by Reall-Santos (1901.11535):
        Delta S(M, J) = - (Delta I_E)_{T, Omega} = + pi M_Pl^2 beta * J[Delta L]
    WAIT A SECOND! Check Schwarzschild (u = 0) against Reall-Santos (1901.11535) Eq. (3.7) & (3.11)
    and Cano-Ruiperez (1901.01315)!
    For C^2 = 48^2 M^4 / r^12 (strictly POSITIVE everywhere!):
        J[C^2] > 0 => Delta S(M, J) = + pi M_Pl^2 beta * (c_1/L^6) * J[C^2] > 0 when c_1 > 0!!
    YES!! Positive quartic Wilson coefficient c_1 > 0 gives POSITIVE entropy shift Delta S > 0!
    """
    r, x, u = sp.symbols("r x u", real=True, positive=True)
    # Rescale r = r_+ * rho (rho in [1, infty)), a = u * r_+, M = r_+ * (1 + u^2) / 2.
    # Let z = rho - I * u * x, zbar = rho + I * u * x, so rho^2 + u^2 x^2 = z * zbar.
    rho = sp.Symbol("rho", real=True, positive=True)
    z = rho - sp.I * u * x
    zbar = rho + sp.I * u * x
    # Psi2_hat = -M_hat / z^3 where M_hat = (1 + u^2) / 2 (so Psi_2 = Psi2_hat / r_+^2).
    M_hat = (1 + u**2) / 2
    Psi2 = -M_hat / z**3
    Psi2b = -M_hat / zbar**3

    # Complex invariants:
    # C_hat + i Ct_hat = 48 Psi2^2  (units r_+^{-4})
    # C_hat = 24 (Psi2^2 + Psi2b^2),  Ct_hat = -24 i (Psi2^2 - Psi2b^2)
    # I3_hat = -48 (Psi2^3 + Psi2b^3)  [CHECK SIGN FROM CONTROL 1!]
    # Let's compute pure holomorphic integrals F_k(u) = int_1^infty drho int_{-1}^1 dx (rho^2 + u^2 x^2) / z^k
    # AND mixed integrals G_{p,q}(u) = int_1^infty drho int_{-1}^1 dx (rho^2 + u^2 x^2) / (z^p zbar^q)!
    # Notice: rho^2 + u^2 x^2 = z * zbar!
    # So (z * zbar) / (z^p zbar^q) = 1 / (z^{p-1} zbar^{q-1})!!
    # THAT MAKES EVERY SINGLE INTEGRAL ELEMENTARY!!
    def integrate_z(p, q):
        """Exact closed-form int_1^infty drho int_{-1}^1 dx 1 / ((rho - i u x)^(p-1) (rho + i u x)^(q-1))."""
        integrand = sp.together(1 / (z**(p - 1) * zbar**(q - 1)))
        # First integrate over rho from 1 to oo, or x from -1 to 1!
        # Wait: integrating over x from -1 to 1 first or rho? Let's test both — for p=1 or q=1 it's trivial;
        # for general (p,q), let's use partial fractions / exact SymPy integration!
        if q == 0:
            # int_1^oo int_{-1}^1 zbar / z^{p-1} dx drho
            # Write zbar = z + 2 i u x, or integrate rho first:
            # int_1^oo (rho + i u x) / (rho - i u x)^{p-1} drho
            # Let w = rho - i u x => rho + i u x = w + 2 i u x.
            # int = [ -w^{-(p-3)}/(p-3) - 2 i u x w^{-(p-2)}/(p-2) ]_{rho=1}^{oo}
            w1 = 1 - sp.I * u * x
            term_rho = 1 / ((p - 3) * w1**(p - 3)) + 2 * sp.I * u * x / ((p - 2) * w1**(p - 2))
            res = sp.integrate(term_rho, (x, -1, 1))
            return sp.simplify(sp.together(res))
        else:
            # Exact substitution: for p = q (real positive integrand 1 / (rho^2 + u^2 x^2)^{p-1}):
            if p == q:
                n = p - 1
                # int_{-1}^1 dx / (rho^2 + u^2 x^2)^n
                # Use exact recurrence or integrate x first then rho!
                # Actually reverse order: substitute t = u x / rho -> no, just integrate over rho first or x first!
                # Even cleaner: use exact indefinite integral in x, evaluate at x=1 and x=-1, then integrate rho from 1 to oo!
                # Wait: int_1^oo drho int_{-1}^1 dx (rho^2 + u^2 x^2)^{-n}:
                # Set x = rho * tan(phi) / u => easy! Or polar coordinates in (rho, y = u x) plane!
                # In (rho, y) plane: region is rho >= 1, |y| <= u.
                # Split at y = +- u: integral = (1/u) int_{-u}^u dy int_1^oo drho (rho^2 + y^2)^{-n}.
                # Use exact reduction formula for I_n(y) = int_1^oo drho / (rho^2 + y^2)^n!
                y = sp.Symbol("y", real=True)
                # I_1(y) = (pi/2 - atan(1/y)) / y = atan(y) / y
                # Reduction: I_{n+1}(y) = (1 / (2 n y^2)) * [ (2n - 1) I_n(y) - 1 / (1 + y^2)^n ]
                I_cur = sp.atan(y) / y
                for k in range(1, n):
                    I_cur = ((2 * k - 1) * I_cur - 1 / (1 + y**2)**k) / (2 * k * y**2)
                # Now integrate (2/u) * I_cur from y = 0 to y = u!
                # Wait: I_cur is a linear combination of atan(y)/y^{2n-1} and rational functions!
                res = (2 / u) * sp.integrate(sp.simplify(I_cur), (y, 0, u))
                return sp.simplify(sp.together(res))
            raise ValueError(f"Unsupported (p,q)=({p},{q})")

    # Compute exact F_9 = int zbar / z^8 (for I3 ~ Psi2^3 ~ 1/z^9)
    # Compute exact F_12 = int zbar / z^11 (for (Psi2^2)^2 ~ 1/z^12)
    # Compute exact G_66 = int 1 / (z^5 zbar^5) (for |Psi2|^4 ~ 1/(z^6 zbar^6))
    F9 = integrate_z(9, 0)
    F12 = integrate_z(12, 0)
    G66 = integrate_z(6, 6)
    return {
        "u": u,
        "M_hat": M_hat,
        "F9": F9,
        "F12": F12,
        "G66": G66,
    }


if __name__ == "__main__":
    print("=== Control 1: Direct 4D Kerr Riemann/Weyl vs Petrov Type-D Psi_2 ===")
    ctrl1 = verify_petrov_type_d_direct_4d()
    print(json.dumps(ctrl1, indent=2))
    assert ctrl1["max_Ricci"] < 1e-12, f"Ricci not zero: {ctrl1['max_Ricci']}"
    assert ctrl1["C_rel_err"] < 1e-12
    assert ctrl1["Ct_rel_err"] < 1e-12
    assert ctrl1["I3_rel_err"] < 1e-12
    assert ctrl1["I3t_rel_err"] < 1e-12
    print("CONTROL 1 PASSED TO MACHINE PRECISION (< 1e-12)!")

    print("\n=== Exact Closed-Form Reall-Santos Integrals ===")
    res = compute_exact_reall_santos_integrals()
    u = res["u"]
    M_hat = res["M_hat"]
    F9, F12, G66 = res["F9"], res["F12"], res["G66"]
    print("F9 (holomorphic int zbar/z^8) =", F9)
    print("F12 (holomorphic int zbar/z^11) =", F12)
    print("G66 (mixed int (z zbar)^(-5)) =", G66)

    # Now assemble exact dimensionless J[O] * r_+^{dim-3}:
    # Remember: Psi_2 = -M_hat / (r_+^2 z^3), M = r_+ * M_hat = r_+ (1+u^2)/2.
    # Let's express EVERYTHING in units of M (the fixed physical black hole mass!),
    # since r_+ = 2 M / (1 + u^2) and beta = 4 pi r_+ (1+u^2)/(1-u^2) = 8 pi M / (1 - u^2)!
    # Wait: Delta S(M, J) / (M_Pl^2 / L^4) for cubic, and / (M_Pl^2 / L^6) for quartic:
    # For cubic I3 = s_I3 * 96 Re(Psi_2^3) = s_I3 * 96 * (-M^3) * Re(1/z^9) / r_+^9
    # Wait: Psi_2 = -M / (r_+^3 z^3) -> Psi_2^3 = -M^3 / (r_+^9 z^9)!
    # Check Control 1 sign!
    s_I3 = ctrl1["signs"]["I3"]
    # J[I3] = r_+^3 * s_I3 * 96 * (-M^3 / r_+^9) * Re(F9) = -96 * s_I3 * (M^3 / r_+^6) * Re(F9)
    # Since r_+ = 2 M / (1+u^2), M^3 / r_+^6 = (1+u^2)^6 / (64 M^3).
    # Multiply by pi * beta = pi * 8 pi M / (1 - u^2) = 8 pi^2 M / (1 - u^2):
    # Wait: DOES (1 - u^2) CANCEL in Re(F9) / (1 - u^2)?! OR DOES Delta S DIVERGE AT EXTREMALITY u -> 1?!
    # CHECK RIGHT NOW!!
    ReF9 = sp.simplify(sp.re(F9))
    ImF9 = sp.simplify(sp.im(F9))
    ReF12 = sp.simplify(sp.re(F12))
    ImF12 = sp.simplify(sp.im(F12))
    print("\n--- Exact Real/Imag Parts (Parity-Even vs Parity-Odd!) ---")
    print("Re(F9)  =", sp.factor(ReF9))
    print("Im(F9)  =", sp.factor(ImF9))
    print("Re(F12) =", sp.factor(ReF12))
    print("Im(F12) =", sp.factor(ImF12))
    print("G66     =", sp.factor(G66))

    # Build J[O] in dimensionless units:
    # C = 48 Re(Psi_2^2) = 48 M^2/r_+^6 * Re(1/z^6)
    # Ct = 48 s_Ct Im(Psi_2^2)
    # Therefore:
    # C^2  = 48^2 M^4/r_+^12 * (1/2) [ Re(1/z^12) + 1/(z^6 zbar^6) ] = 1152 M^4/r_+^12 * (Re(F12) + G66)
    # Ct^2 = 48^2 M^4/r_+^12 * (1/2) [ 1/(z^6 zbar^6) - Re(1/z^12) ] = 1152 M^4/r_+^12 * (G66 - Re(F12))
    # C*Ct = 48^2 s_Ct M^4/r_+^12 * (1/2) Im(1/z^12) = 0 by theta -> pi-theta parity!
    # Check: Im(F9) == 0 and Im(F12) == 0 identically by reflection symmetry x -> -x!
    # And what about J_hat(u) = pi * (beta / M) * M^k * J[O] (exact Delta S(M, J) coefficient!)?
    # Note: Delta S(M, J) = - (Delta I_E)_{T, Omega} has factor beta = 8 pi M / (1 - u^2)!!
    # Wait: AT FIXED (T, Omega), Delta I_E = - pi M_Pl^2 beta J[Delta L] diverges as 1/(1-u^2) ONLY IF J[Delta L] doesn't vanish at u=1,
    # NO!! Reall-Santos Eq. (2.11) says: (Delta S)_{M, J} = - (Delta I_E)_{T, Omega} ONLY at FIXED (T, Omega) -> wait:
    # Delta G(T, Omega) = Delta I_E / beta = - pi M_Pl^2 J[Delta L] is FINITE as T -> 0 (u -> 1)!!
    # Let's check BOTH Delta G(T, Omega) AND (Delta S)_{M, J} = - beta * Delta G(T, Omega) vs fixed (M, J)!
    # WAIT A SECOND! Recall Reall-Santos (1901.11535) Eq. (2.21):
    # At fixed (M, J), Delta S(M, J) = - (1/T) Delta G(T, Omega) = - Delta I_E(T, Omega)!
    # Does Delta S(M, J) REALLY scale as 1/(1-u^2) -> +oo as T -> 0 (extremality)?!
    # CHECK! In Schwarzschild-like extremal RN, Delta S(M, Q) diverges as 1/T because S(M, Q) = pi (M + sqrt(M^2 - Q^2))^2
    # has dS/dM ~ 1/sqrt(M^2 - Q^2) ~ 1/T! So a FINITE shift in the extremality bound Delta(J/M^2)_ext = - Delta G / (M Omega_H)
    # shifts S(M, J) by Delta S(M, J) ~ (dS/dM) * Delta M_ext ~ (1/T) * Delta M_ext!!
    # THAT MEANS THE EXACT FINITE EXTREMALITY SHIFT AT u = 1 IS:
    #     Delta M_ext(J) / M  (or Delta(J/M^2)_ext)  <-->  - Delta G(T -> 0, Omega_H)!!
    # CHECK EVERY FACTOR OF (1 + u^2) AND EVALUATIONS AT u = 0 AND u = 1!!
    J_I3_u = sp.simplify(-96 * s_I3 * ((1 + u**2)**6 / 64) * ReF9)
    J_C2_u = sp.simplify(1152 * ((1 + u**2)**9 / 512) * (ReF12 + G66))
    J_Ct2_u = sp.simplify(1152 * ((1 + u**2)**9 / 512) * (G66 - ReF12))
    print("\n=== Exact Dimensionless Free-Energy Shift -Delta G / (pi M_Pl^2 / (L^{2n} M^{2n-3})) ===")
    print("J_I3(u)  =", sp.factor(J_I3_u))
    print("J_C2(u)  =", sp.factor(J_C2_u))
    print("J_Ct2(u) =", sp.factor(J_Ct2_u))
    print("\n--- Schwarzschild Limit (u -> 0) ---")
    print("J_I3(0)  =", sp.limit(J_I3_u, u, 0))
    print("J_C2(0)  =", sp.limit(J_C2_u, u, 0))
    print("J_Ct2(0) =", sp.limit(J_Ct2_u, u, 0))
    print("\n--- Extremal Kerr Limit (u -> 1, chi -> 1) ---")
    print("J_I3(1)  =", sp.limit(J_I3_u, u, 1), "=", float(sp.limit(J_I3_u, u, 1)))
    print("J_C2(1)  =", sp.limit(J_C2_u, u, 1), "=", float(sp.limit(J_C2_u, u, 1)))
    print("J_Ct2(1) =", sp.limit(J_Ct2_u, u, 1), "=", float(sp.limit(J_Ct2_u, u, 1)))
    print("Ratio J_Ct2(1) / J_C2(1) =", sp.simplify(sp.limit(J_Ct2_u, u, 1) / sp.limit(J_C2_u, u, 1)), "=", float(sp.limit(J_Ct2_u, u, 1) / sp.limit(J_C2_u, u, 1)))
    print("Sum J_C2(1) + J_Ct2(1)   =", sp.simplify(sp.limit(J_C2_u + J_Ct2_u, u, 1)), "=", float(sp.limit(J_C2_u + J_Ct2_u, u, 1)))
    print("Diff J_C2(1) - J_Ct2(1)  =", sp.simplify(sp.limit(J_C2_u - J_Ct2_u, u, 1)), "=", float(sp.limit(J_C2_u - J_Ct2_u, u, 1)))

    # Check sign-change roots of J_I3(u) in (0, 1)!
    roots_I3 = sp.nroots(sp.numer(sp.together(J_I3_u)))
    real_roots = sorted([float(rt.evalf()) for rt in roots_I3 if abs(sp.im(rt.evalf())) < 1e-12 and 0 < float(sp.re(rt.evalf())) < 1])
    print("\nSign-change roots of J_I3(u) in (0, 1):", real_roots)
    for ur in real_roots:
        chi_r = 2 * ur / (1 + ur**2)
        print(f"  u* = {ur:.10f}  <==>  chi* = a/M = {chi_r:.10f}")
