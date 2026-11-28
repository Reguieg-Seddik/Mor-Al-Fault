"""Reduced fault-reactivation benchmarks built from published formulations.

Three benchmarks share the GMB scenario representation, the initial stress
state and the Coulomb margin of M0, but replace its hand-chosen pressure and
stress-path terms by published solutions:

L1  FSP-type (monotone).  Radial (Theis) pressure diffusion from the injector
    and the Mohr-Coulomb margin with pore-pressure change only, as in the
    Fault Slip Potential approach (Walsh and Zoback, 2016; Walsh et al.,
    2017).  Fault hydraulic architecture enters through image wells with a
    reflection coefficient (Ferris et al., 1962; Yaxley, 1987): sealing 1,
    intermediate 0.5, conductive 0 (transparent).  A closed compartment adds
    a no-flow boundary behind the injector.

L2  Poroelastic (monotone in injection, non-monotone in space and time).
    L1 pore pressure plus the total-stress change of a fluid line source in
    a linear poroelastic plane-strain medium (Rudnicki, 1986; Wang, 2000):
        sigma_rr = -eta A [E1(u) + (1 - exp(-u)) / u]
        sigma_tt = -eta A [E1(u) - (1 - exp(-u)) / u]   (tension positive)
    with u = r^2 / (4 kappa t) and eta = alpha (1 - 2 nu) / (2 (1 - nu)).
    Injection stops after one year; the margin is followed for two years, so
    post-shut-in pressure diffusion and poroelastic stressing (Segall and Lu,
    2015; Chang and Segall, 2016) can control the critical time.

L3  Fault valve (non-monotone in injection).  L1 plus hydraulic opening when
    the injection overpressure reaches a fraction lambda of the least
    principal effective stress (Hubbert and Willis, 1957; Sibson, 1990,
    1992).  Opening diverts a fraction (1 - rho) of the injected fluid out of
    the reservoir, represented exactly by Theis rate superposition.  A larger
    injection opens the valve earlier and can therefore leave less pressure
    at the fault than a moderate injection that never opens it.

All three are monotone or linear in their published parts; the valve
threshold and retention in L3 are instance parameters with literature-based
ranges, not calibrated values.  Units: MPa, m, s.  Stresses are compression
positive except inside the line-source helper, which follows the
tension-positive convention of the cited solutions.
"""

from __future__ import annotations

from math import cos, exp, log, radians, sin, sqrt

import numpy as np

from .reduced_model import ModelResult, ReducedFaultModel, Scenario

YEAR_S = 365.25 * 86_400.0


def exp1(u: np.ndarray | float) -> np.ndarray:
    """Exponential integral E1 (Abramowitz and Stegun 5.1.53 and 5.1.56).

    Absolute error below 2e-7 for u <= 1 and relative error below 5e-5 for
    u > 1; E1 is set to 0 for u > 700 to avoid underflow.
    """

    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    small = (u > 0.0) & (u <= 1.0)
    large = (u > 1.0) & (u <= 700.0)
    us = u[small]
    out[small] = (-np.log(us) - 0.57721566 + 0.99999193 * us - 0.24991055 * us**2
                  + 0.05519968 * us**3 - 0.00976004 * us**4 + 0.00107857 * us**5)
    ul = u[large]
    num = ul**2 + 2.334733 * ul + 0.250621
    den = ul**2 + 3.330657 * ul + 1.681534
    out[large] = num / den * np.exp(-ul) / ul
    if np.any(u <= 0.0):
        raise ValueError("E1 requires u > 0")
    return out


def line_source_stress(u: np.ndarray, amplitude: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    """Radial and tangential total-stress change of a 2D fluid line source.

    Tension positive; ``amplitude`` is the source amplitude A of the pressure
    p = A E1(u).  Derived from sigma_rr + sigma_tt = -2 eta p and radial
    equilibrium (Rudnicki, 1986; Wang, 2000, Sect. 7).
    """

    e1 = exp1(u)
    tail = (1.0 - np.exp(-u)) / u
    return -eta * amplitude * (e1 + tail), -eta * amplitude * (e1 - tail)


class _TheisBase(ReducedFaultModel):
    """Shared Theis pressure field, image wells and segment geometry."""

    reflection = {"sealing": 1.0, "intermediate": 0.5, "conductive": 0.0}
    # Competing segments: dip offsets (deg) as in M0 and relative distances.
    segment_geometry = {
        "single_planar": ((0.0, 1.0),),
        "segmented": ((-10.0, 1.12), (0.0, 1.0), (10.0, 1.06)),
        "relay_connected": ((-15.0, 0.95), (15.0, 1.18)),
    }

    def __init__(
        self,
        *,
        specific_storage_pa_inverse: float = 1.5e-10,
        completion_radius_m: float = 100.0,
        injection_duration_s: float = YEAR_S,
        horizon_s: float = 2.0 * YEAR_S,
        shut_in: bool = False,
        fluid_viscosity_pa_s: float = 1.0e-3,
        time_steps: int = 41,
        **kwargs: float,
    ) -> None:
        super().__init__(time_steps=time_steps, **kwargs)
        if specific_storage_pa_inverse <= 0.0 or completion_radius_m <= 0.0:
            raise ValueError("storage and completion radius must be positive")
        self.specific_storage = specific_storage_pa_inverse
        self.completion_radius = completion_radius_m
        self.injection_duration = injection_duration_s
        self.horizon = horizon_s
        self.shut_in = shut_in
        self.viscosity = fluid_viscosity_pa_s
        # Avoid t = 0 (E1 undefined); first point is 1/40 of the horizon.
        self.time_s = np.linspace(horizon_s / (time_steps - 1), horizon_s, time_steps - 1)
        self.times = self.time_s / horizon_s

    # -- pressure ------------------------------------------------------------
    def diffusivity(self, scenario: Scenario) -> float:
        k = 10.0 ** scenario.reservoir_log10_permeability_m2
        return k / (self.viscosity * self.specific_storage)

    def amplitude(self, scenario: Scenario) -> float:
        """Source amplitude A such that the overpressure at the completion
        radius equals the injection intensity at the end of injection."""

        kappa = self.diffusivity(scenario)
        u_c = self.completion_radius**2 / (4.0 * kappa * self.injection_duration)
        return scenario.injection_intensity_mpa / float(exp1(u_c))

    def _source_history(self, scenario: Scenario, r: float, kappa: float) -> np.ndarray:
        """E1 kernel at distance r for unit amplitude, with optional shut-in."""

        t = self.time_s
        kernel = exp1(r**2 / (4.0 * kappa * t))
        if self.shut_in:
            after = t > self.injection_duration
            kernel[after] -= exp1(r**2 / (4.0 * kappa * (t[after] - self.injection_duration)))
        return kernel

    def fault_pressure(self, scenario: Scenario, distance: float) -> np.ndarray:
        """Pore-pressure change on the fault at reservoir level."""

        kappa = self.diffusivity(scenario)
        a = self.amplitude(scenario)
        r_coef = self.reflection[scenario.configuration.fault_hydraulic_architecture]
        p = (1.0 + r_coef) * self._source_history(scenario, distance, kappa)
        if scenario.configuration.well_fault_relation == "closed_compartment":
            # No-flow boundary behind the injector at the same distance:
            # first-order images at 3d (and their reflection in the fault).
            p = p + (1.0 + r_coef) * self._source_history(scenario, 3.0 * distance, kappa)
        return a * p

    # -- stresses ------------------------------------------------------------
    def stress_change(self, scenario: Scenario, distance: float) -> tuple[np.ndarray, np.ndarray]:
        """Compression-positive change of horizontal and vertical total stress."""

        zero = np.zeros_like(self.time_s)
        return zero, zero

    def evaluate(self, scenario: Scenario) -> ModelResult:
        best, initial_best = float("inf"), float("inf")
        critical_segment, critical_index, max_dp = -1, 0, 0.0
        d0 = scenario.well_fault_distance_m
        for seg, (offset, dist_factor) in enumerate(self.segment_geometry[scenario.configuration.structural_continuity]):
            dip = min(85.0, max(5.0, scenario.fault_dip_deg + offset))
            sigma_n0, tau0 = self._initial_tractions(scenario, dip)
            initial = (scenario.friction_coefficient * (sigma_n0 - scenario.initial_pressure_mpa)
                       + scenario.cohesion_mpa - abs(tau0))
            initial_best = min(initial_best, initial)
            distance = d0 * dist_factor
            dp = self.fault_pressure(scenario, distance)
            dsh, dsv = self.stress_change(scenario, distance)
            d = radians(dip)
            s2, c2, sc = sin(d) ** 2, cos(d) ** 2, sin(d) * cos(d)
            sigma_n = sigma_n0 + dsh * s2 + dsv * c2
            tau = tau0 + (dsv - dsh) * sc
            margin = (scenario.friction_coefficient * (sigma_n - scenario.initial_pressure_mpa - dp)
                      + scenario.cohesion_mpa - np.abs(tau))
            i = int(np.argmin(margin))
            max_dp = max(max_dp, float(np.max(dp)))
            if margin[i] < best:
                best, critical_segment, critical_index = float(margin[i]), seg, i
        if scenario.injection_intensity_mpa == 0.0:
            best = min(best, initial_best)
        return ModelResult(margin_mpa=best, initial_margin_mpa=initial_best, failed=best <= 0.0,
                           critical_segment=critical_segment,
                           critical_time_fraction=float(self.times[critical_index]),
                           maximum_pressure_increase_mpa=max_dp,
                           segment_count=len(self.segment_geometry[scenario.configuration.structural_continuity]))


class FSPTypeFaultModel(_TheisBase):
    """L1: Theis pressure + Mohr-Coulomb, pore-pressure change only."""

    benchmark_name = "L1"


class PoroelasticFaultModel(_TheisBase):
    """L2: L1 pressure plus line-source poroelastic stressing, with shut-in."""

    benchmark_name = "L2"

    def __init__(self, *, biot_coefficient: float = 0.8, poisson_ratio: float = 0.25, **kwargs: float) -> None:
        kwargs.setdefault("shut_in", True)
        super().__init__(**kwargs)
        if not 0.0 < biot_coefficient <= 1.0 or not 0.0 < poisson_ratio < 0.5:
            raise ValueError("invalid poroelastic constants")
        self.eta = biot_coefficient * (1.0 - 2.0 * poisson_ratio) / (2.0 * (1.0 - poisson_ratio))

    def stress_change(self, scenario: Scenario, distance: float) -> tuple[np.ndarray, np.ndarray]:
        kappa = self.diffusivity(scenario)
        a = self.amplitude(scenario)
        u = distance**2 / (4.0 * kappa * self.time_s)
        srr, stt = line_source_stress(u, a, self.eta)
        if self.shut_in:
            after = self.time_s > self.injection_duration
            u2 = distance**2 / (4.0 * kappa * (self.time_s[after] - self.injection_duration))
            srr2, stt2 = line_source_stress(u2, a, self.eta)
            srr[after] -= srr2
            stt[after] -= stt2
        # Fault point at reservoir level: radial = horizontal, tangential = vertical.
        return -srr, -stt


class FaultValveModel(_TheisBase):
    """L3: L1 plus a hydraulic valve that diverts injection once opened."""

    benchmark_name = "L3"

    def __init__(self, *, opening_fraction: float = 0.8, retention: float = 0.15, **kwargs: float) -> None:
        super().__init__(**kwargs)
        if not 0.0 < opening_fraction <= 1.5 or not 0.0 <= retention <= 1.0:
            raise ValueError("invalid valve parameters")
        self.opening_fraction = opening_fraction
        self.retention = retention

    def opening_time(self, scenario: Scenario) -> float | None:
        sigma_v = self.vertical_stress_mpa
        sigma_3 = min(sigma_v, sigma_v * scenario.horizontal_vertical_stress_ratio)
        threshold = self.opening_fraction * (sigma_3 - scenario.initial_pressure_mpa)
        if threshold <= 0.0:
            return 0.0
        kappa = self.diffusivity(scenario)
        a = self.amplitude(scenario)
        p_well = a * exp1(self.completion_radius**2 / (4.0 * kappa * self.time_s))
        hit = np.flatnonzero(p_well >= threshold)
        if not len(hit):
            return None
        j = int(hit[0])
        if j == 0:
            return float(self.time_s[0])
        # Linear interpolation between grid times.
        t0, t1, p0, p1 = self.time_s[j - 1], self.time_s[j], p_well[j - 1], p_well[j]
        return float(t0 + (threshold - p0) / (p1 - p0) * (t1 - t0))

    def _source_history(self, scenario: Scenario, r: float, kappa: float) -> np.ndarray:
        kernel = super()._source_history(scenario, r, kappa)
        t_open = self.opening_time(scenario)
        if t_open is not None:
            after = self.time_s > t_open
            kernel[after] -= (1.0 - self.retention) * exp1(r**2 / (4.0 * kappa * (self.time_s[after] - t_open)))
        return kernel


LITERATURE_MODELS = {"L1": FSPTypeFaultModel, "L2": PoroelasticFaultModel, "L3": FaultValveModel}
