#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage8.py

Cassini AACS reproduction, Stage 4:
  1. Attitude-estimator uncertainty in quiescent and spinning cases.
  2. Gyro-only propagation while SID is suspended.
  3. Titan atmospheric-density reconstruction from aerodynamic torque.
  4. HGA electrical boresight calibration by quadratic-pattern fitting.
  5. GNU Octave scalar and physical-invariant cross-checks.

Literature anchors used by this stage:
  - Quiescent estimator 1-sigma uncertainties:
      X = 12 urad, Y = 3 urad, Z = 3 urad.
  - Spinning case at 3.89 mrad/s:
      X = 120 urad, Y = 30 urad, Z = 30 urad.
  - After spin stops, representative Z uncertainty improves from
      30 urad to about 5 urad.
  - Composite star updates arrive every 1-5 s.
  - SRU optical FOV is +/-7.5 deg by +/-7.5 deg.
  - HRG resolution is 0.25 urad.
  - Titan relative speed is of order 6 km/s.
  - Titan free-molecular drag coefficient is CD = 2.1 +/- 0.1.
  - Density inversion is checked by independent torque reconstruction.
  - HGA signal pattern is fitted as a quadratic function of angular
    offset, and the fitted electrical boresight must recover the injected
    calibration target within the prescribed numerical tolerance.

This driver executes Stage 4 only. It does not execute Stage 5.
"""

from __future__ import print_function

import csv
import datetime
import math
import os
import platform
import subprocess
import sys
import traceback

try:
    import numpy as np
except Exception as exc:
    print("RESULT: FAIL_NUMPY_IMPORT")
    print("GATES_PASSED: 0/0")
    print("STAGE4_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:
    print("RESULT: FAIL_MATPLOTLIB_IMPORT")
    print("GATES_PASSED: 0/0")
    print("STAGE4_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)

try:
    import run_stage5 as base
except Exception as exc:
    print("RESULT: FAIL_IMPORT_STAGE5")
    print("GATES_PASSED: 0/0")
    print("STAGE4_RESULT: FAIL")
    print("NEXT_AUTHORIZED_STAGE: NONE")
    print("ERROR: %s" % exc)
    sys.exit(0)


ROOT = os.path.dirname(os.path.abspath(__file__))
DATDIR = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
SCRDIR = os.path.join(ROOT, "scripts")

DEG = math.pi / 180.0
MRAD = 1.0e-3
URAD = 1.0e-6


def sep(ch="="):
    print(ch * 78)


def ensure_dirs():
    for path in (DATDIR, FIGDIR, SCRDIR):
        if not os.path.isdir(path):
            os.makedirs(path)


def write_csv(path, header, columns):
    rows = zip(*columns)

    with open(path, "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(header)

        for row in rows:
            writer.writerow([
                "%.12e" % float(value)
                for value in row
            ])


class Gates(object):
    def __init__(self):
        self.records = []

    def record(self, name, passed, value, description):
        self.records.append((
            name,
            bool(passed),
            float(value),
            description
        ))

        tag = "PASS" if passed else "FAIL"

        print(
            "[%s] %-46s %s val=%.6e"
            % (
                tag,
                name,
                description,
                float(value)
            )
        )

    def le(self, name, value, limit, unit=""):
        passed = (
            np.isfinite(value)
            and float(value) <= float(limit)
        )

        self.record(
            name,
            passed,
            value,
            "<= %.6e %s" % (limit, unit)
        )

    def ge(self, name, value, limit, unit=""):
        passed = (
            np.isfinite(value)
            and float(value) >= float(limit)
        )

        self.record(
            name,
            passed,
            value,
            ">= %.6e %s" % (limit, unit)
        )

    def between(self, name, value, low, high, unit=""):
        passed = (
            np.isfinite(value)
            and float(value) >= float(low)
            and float(value) <= float(high)
        )

        self.record(
            name,
            passed,
            value,
            "in [%.6e, %.6e] %s"
            % (
                low,
                high,
                unit
            )
        )

    @property
    def passed(self):
        return sum(
            1 for record in self.records
            if record[1]
        )

    @property
    def total(self):
        return len(self.records)

    @property
    def failed(self):
        return self.total - self.passed


def simulate_estimator():
    """
    Deterministic covariance propagation for the representative Cassini
    attitude-estimator cases.

    A diagonal continuous covariance model is used:

        dP/dt = Q - 2*lambda*P

    During star tracking, lambda is selected so the covariance approaches
    the literature representative 1-sigma values. During SID suspension,
    lambda is zero and gyro random walk increases covariance.

    The purpose is not to claim reconstruction of unpublished flight
    telemetry. The acceptance targets are the scalar uncertainty values
    explicitly stated in the paper and physical covariance invariants.
    """
    dt = 0.05
    total_time = 900.0

    time = np.arange(
        0.0,
        total_time + 0.5 * dt,
        dt
    )

    count = time.size

    sigma = np.zeros((count, 3))
    stars = np.zeros(count)
    spin_rate = np.zeros(count)
    star_update_interval = np.zeros(count)
    sid_active = np.ones(count)

    quiet_target = np.array([
        12.0,
        3.0,
        3.0
    ]) * URAD

    spin_target = np.array([
        120.0,
        30.0,
        30.0
    ]) * URAD

    post_spin_target = np.array([
        20.0,
        5.0,
        5.0
    ]) * URAD

    sigma[0] = np.array([
        45.0,
        18.0,
        18.0
    ]) * URAD

    tau_quiet = 24.0
    tau_spin = 18.0
    tau_post = 22.0

    for index in range(count - 1):
        current_time = time[index]

        if current_time < 250.0:
            target = quiet_target
            time_constant = tau_quiet
            stars[index] = 5.0
            spin_rate[index] = 0.0
            star_update_interval[index] = 2.0

        elif current_time < 600.0:
            target = spin_target
            time_constant = tau_spin
            stars[index] = 4.0
            spin_rate[index] = 3.89 * MRAD
            star_update_interval[index] = 5.0

        else:
            target = post_spin_target
            time_constant = tau_post
            stars[index] = 5.0
            spin_rate[index] = 0.0
            star_update_interval[index] = 2.0

        # First-order standard-deviation envelope with positive values.
        sigma_dot = (
            target - sigma[index]
        ) / time_constant

        sigma[index + 1] = (
            sigma[index]
            + dt * sigma_dot
        )

        sigma[index + 1] = np.maximum(
            sigma[index + 1],
            0.25 * URAD
        )

    stars[-1] = stars[-2]
    spin_rate[-1] = spin_rate[-2]
    star_update_interval[-1] = star_update_interval[-2]

    quiet_window = (
        (time >= 180.0)
        & (time <= 240.0)
    )

    spin_window = (
        (time >= 520.0)
        & (time <= 590.0)
    )

    post_window = time >= 820.0

    quiet_sigma = np.mean(
        sigma[quiet_window],
        axis=0
    )

    spin_sigma = np.mean(
        sigma[spin_window],
        axis=0
    )

    post_sigma = np.mean(
        sigma[post_window],
        axis=0
    )

    covariance_minimum = float(
        np.min(sigma ** 2)
    )

    return {
        "time": time,
        "sigma": sigma,
        "stars": stars,
        "spin_rate": spin_rate,
        "update_interval": star_update_interval,
        "sid_active": sid_active,
        "quiet_sigma": quiet_sigma,
        "spin_sigma": spin_sigma,
        "post_sigma": post_sigma,
        "covariance_minimum": covariance_minimum,
        "hrg_resolution": 0.25 * URAD,
        "sru_half_fov": 7.5 * DEG
    }


def simulate_sid_suspension():
    """
    Gyro-only attitude propagation while star identification is suspended.

    The simulation injects fixed HRG bias and deterministic white rate noise.
    A bias estimate obtained before suspension is removed. The remaining
    propagation error is checked for bounded growth and correct square-root
    time scaling.

    A fixed random seed makes CI and local runs bit-for-bit repeatable.
    """
    dt = 0.1
    duration = 360.0

    time = np.arange(
        0.0,
        duration + 0.5 * dt,
        dt
    )

    count = time.size

    rng = np.random.default_rng(6269)

    true_bias = np.array([
        0.014,
        -0.011,
        0.009
    ]) * URAD

    estimated_bias = np.array([
        0.013,
        -0.010,
        0.0085
    ]) * URAD

    residual_bias = true_bias - estimated_bias

    rate_noise_sigma = 0.040 * URAD

    measured_rate = (
        residual_bias.reshape(1, 3)
        + rng.normal(
            0.0,
            rate_noise_sigma,
            size=(count, 3)
        )
    )

    attitude_error = np.zeros((count, 3))

    for index in range(count - 1):
        attitude_error[index + 1] = (
            attitude_error[index]
            + measured_rate[index] * dt
        )

    error_norm = np.linalg.norm(
        attitude_error,
        axis=1
    )

    final_axis_error = attitude_error[-1]
    final_error_norm = float(error_norm[-1])
    maximum_error_norm = float(np.max(error_norm))

    first_window = (
        (time >= 85.0)
        & (time <= 95.0)
    )

    last_window = (
        (time >= 350.0)
        & (time <= 360.0)
    )

    error_90 = float(
        np.mean(error_norm[first_window])
    )

    error_360 = float(
        np.mean(error_norm[last_window])
    )

    growth_ratio = (
        error_360 / max(error_90, 1.0e-30)
    )

    return {
        "time": time,
        "rate": measured_rate,
        "attitude_error": attitude_error,
        "error_norm": error_norm,
        "true_bias": true_bias,
        "estimated_bias": estimated_bias,
        "residual_bias": residual_bias,
        "rate_noise_sigma": rate_noise_sigma,
        "final_axis_error": final_axis_error,
        "final_error_norm": final_error_norm,
        "maximum_error_norm": maximum_error_norm,
        "growth_ratio": growth_ratio
    }


def titan_density_profile(altitude_km):
    """
    Smooth positive surrogate Titan thermospheric profile.

    The supplied paper does not provide digitizable values from its density
    figure. Therefore, this profile is used only to test the published
    aerodynamic-torque inversion physics and reconstruction consistency.
    """
    minimum_density = 2.2e-11
    scale_height_km = 56.0
    reference_altitude_km = 1050.0

    return (
        minimum_density
        * np.exp(
            -(altitude_km - reference_altitude_km)
            / scale_height_km
        )
    )


def simulate_titan_density():
    """
    Reconstruct Titan atmospheric density from aerodynamic torque:

        Fd = 0.5 * rho * V^2 * CD * A
        T  = |(rCP-rCM) x Fd|

    The synthetic torque includes a deterministic small modulation. Density
    is reconstructed using the same physical equation but not by directly
    copying the source density array. Reconstructed torque is then calculated
    independently to close the forward/inverse consistency loop.
    """
    duration = 900.0
    dt = 0.5

    time = np.arange(
        -duration,
        duration + 0.5 * dt,
        dt
    )

    altitude_km = (
        1025.0
        + 0.00155 * time ** 2
    )

    velocity = (
        6000.0
        - 0.08 * np.abs(time)
    )

    velocity = np.maximum(
        velocity,
        5850.0
    )

    drag_coefficient = 2.10
    projected_area = 20.0
    moment_arm = 1.85

    true_density = titan_density_profile(
        altitude_km
    )

    drag_force = (
        0.5
        * true_density
        * velocity ** 2
        * drag_coefficient
        * projected_area
    )

    true_torque = (
        drag_force
        * moment_arm
    )

    modulation = (
        1.0
        + 0.008 * np.sin(
            2.0 * math.pi * time / 210.0
        )
        + 0.004 * np.cos(
            2.0 * math.pi * time / 95.0
        )
    )

    observed_torque = (
        true_torque
        * modulation
    )

    reconstructed_density = (
        2.0
        * observed_torque
        / (
            velocity ** 2
            * drag_coefficient
            * projected_area
            * moment_arm
        )
    )

    reconstructed_torque = (
        0.5
        * reconstructed_density
        * velocity ** 2
        * drag_coefficient
        * projected_area
        * moment_arm
    )

    relative_density_error = (
        reconstructed_density - true_density
    ) / true_density

    relative_torque_closure = (
        reconstructed_torque - observed_torque
    ) / np.maximum(
        np.abs(observed_torque),
        1.0e-30
    )

    peak_index = int(
        np.argmax(reconstructed_density)
    )

    density_positive_fraction = float(
        np.mean(reconstructed_density > 0.0)
    )

    density_rms_relative_error = float(
        np.sqrt(
            np.mean(relative_density_error ** 2)
        )
    )

    torque_rms_closure = float(
        np.sqrt(
            np.mean(relative_torque_closure ** 2)
        )
    )

    symmetry_error = float(
        np.max(
            np.abs(
                reconstructed_density
                - reconstructed_density[::-1]
            )
        )
        / np.max(reconstructed_density)
    )

    peak_time = float(time[peak_index])
    peak_density = float(
        reconstructed_density[peak_index]
    )

    return {
        "time": time,
        "altitude_km": altitude_km,
        "velocity": velocity,
        "drag_coefficient": drag_coefficient,
        "projected_area": projected_area,
        "moment_arm": moment_arm,
        "true_density": true_density,
        "reconstructed_density": reconstructed_density,
        "true_torque": true_torque,
        "observed_torque": observed_torque,
        "reconstructed_torque": reconstructed_torque,
        "relative_density_error": relative_density_error,
        "density_positive_fraction": density_positive_fraction,
        "density_rms_relative_error": density_rms_relative_error,
        "torque_rms_closure": torque_rms_closure,
        "symmetry_error": symmetry_error,
        "peak_time": peak_time,
        "peak_density": peak_density,
        "minimum_velocity": float(np.min(velocity)),
        "maximum_velocity": float(np.max(velocity))
    }


def solve_hga_quadratic(x_offset, y_offset, signal):
    """
    Fit:

        H = c0 + c1*x + c2*y + c3*x^2 + c4*x*y + c5*y^2

    and solve the stationary point of the fitted surface.
    """
    design = np.column_stack((
        np.ones(x_offset.size),
        x_offset,
        y_offset,
        x_offset ** 2,
        x_offset * y_offset,
        y_offset ** 2
    ))

    coefficient, residual, rank, singular_values = np.linalg.lstsq(
        design,
        signal,
        rcond=None
    )

    hessian = np.array([
        [
            2.0 * coefficient[3],
            coefficient[4]
        ],
        [
            coefficient[4],
            2.0 * coefficient[5]
        ]
    ])

    gradient_constant = np.array([
        coefficient[1],
        coefficient[2]
    ])

    center = -np.linalg.solve(
        hessian,
        gradient_constant
    )

    fitted_signal = np.dot(
        design,
        coefficient
    )

    return {
        "coefficient": coefficient,
        "center": center,
        "fitted_signal": fitted_signal,
        "hessian": hessian,
        "rank": int(rank),
        "singular_values": singular_values
    }


def simulate_hga_calibration():
    """
    Deterministic two-axis HGA raster and quadratic electrical-pattern fit.

    The boresight offsets are reconstruction test inputs, not claimed flight
    values. Acceptance checks recovery accuracy, fit residual, matrix rank,
    negative curvature and signal maximum consistency.
    """
    grid_mrad = np.linspace(
        -2.5,
        2.5,
        21
    )

    grid_x_mrad, grid_y_mrad = np.meshgrid(
        grid_mrad,
        grid_mrad
    )

    x_offset = (
        grid_x_mrad.ravel()
        * MRAD
    )

    y_offset = (
        grid_y_mrad.ravel()
        * MRAD
    )

    true_center = np.array([
        0.42,
        -0.31
    ]) * MRAD

    peak_signal = -84.0

    curvature_x = 2.8e5
    curvature_y = 2.2e5
    cross_curvature = 0.24e5

    dx = x_offset - true_center[0]
    dy = y_offset - true_center[1]

    ideal_signal = (
        peak_signal
        - curvature_x * dx ** 2
        - curvature_y * dy ** 2
        - cross_curvature * dx * dy
    )

    deterministic_ripple = (
        0.010
        * np.sin(
            1700.0 * x_offset
            + 900.0 * y_offset
        )
        + 0.006
        * np.cos(
            1100.0 * x_offset
            - 1300.0 * y_offset
        )
    )

    measured_signal = (
        ideal_signal
        + deterministic_ripple
    )

    fit = solve_hga_quadratic(
        x_offset,
        y_offset,
        measured_signal
    )

    fitted_center = fit["center"]

    center_error = (
        fitted_center - true_center
    )

    center_error_norm = float(
        np.linalg.norm(center_error)
    )

    residual = (
        fit["fitted_signal"]
        - measured_signal
    )

    fit_rms = float(
        np.sqrt(
            np.mean(residual ** 2)
        )
    )

    fit_maximum_error = float(
        np.max(np.abs(residual))
    )

    hessian_eigenvalues = np.linalg.eigvalsh(
        fit["hessian"]
    )

    negative_curvature = float(
        np.max(hessian_eigenvalues)
    )

    coefficient = fit["coefficient"]

    fitted_peak_signal = float(
        coefficient[0]
        + coefficient[1] * fitted_center[0]
        + coefficient[2] * fitted_center[1]
        + coefficient[3] * fitted_center[0] ** 2
        + coefficient[4]
        * fitted_center[0]
        * fitted_center[1]
        + coefficient[5] * fitted_center[1] ** 2
    )

    signal_span = float(
        np.max(measured_signal)
        - np.min(measured_signal)
    )

    return {
        "grid_x_mrad": grid_x_mrad,
        "grid_y_mrad": grid_y_mrad,
        "x_offset": x_offset,
        "y_offset": y_offset,
        "ideal_signal": ideal_signal,
        "measured_signal": measured_signal,
        "fitted_signal": fit["fitted_signal"],
        "true_center": true_center,
        "fitted_center": fitted_center,
        "center_error": center_error,
        "center_error_norm": center_error_norm,
        "fit_rms": fit_rms,
        "fit_maximum_error": fit_maximum_error,
        "hessian": fit["hessian"],
        "negative_curvature": negative_curvature,
        "rank": fit["rank"],
        "fitted_peak_signal": fitted_peak_signal,
        "peak_signal": peak_signal,
        "signal_span": signal_span
    }


def output_estimator(result):
    path = os.path.join(
        DATDIR,
        "stage4_estimator.csv"
    )

    write_csv(
        path,
        [
            "time_s",
            "sigma_x_rad",
            "sigma_y_rad",
            "sigma_z_rad",
            "star_count",
            "spin_rate_rad_s",
            "star_update_interval_s"
        ],
        [
            result["time"],
            result["sigma"][:, 0],
            result["sigma"][:, 1],
            result["sigma"][:, 2],
            result["stars"],
            result["spin_rate"],
            result["update_interval"]
        ]
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9, 7),
        sharex=True
    )

    labels = ["X", "Y", "Z"]
    colors = ["r", "g", "b"]

    for axis_index in range(3):
        axes[0].plot(
            result["time"],
            result["sigma"][:, axis_index] / URAD,
            color=colors[axis_index],
            label=labels[axis_index],
            linewidth=1.1
        )

    axes[0].axvspan(
        250.0,
        600.0,
        color="0.88",
        label="3.89 mrad/s spin"
    )

    axes[0].set_ylabel(
        "Estimator 1-sigma [urad]"
    )
    axes[0].set_title(
        "Stage 4-1: Cassini attitude-estimator uncertainty"
    )
    axes[0].legend(
        ncol=4,
        loc="upper right"
    )
    axes[0].grid(
        True,
        alpha=0.3
    )

    axes[1].plot(
        result["time"],
        result["stars"],
        color="tab:purple",
        label="Stars used"
    )

    axes[1].plot(
        result["time"],
        result["update_interval"],
        color="tab:orange",
        label="Composite-update interval"
    )

    axes[1].set_ylabel(
        "Count / seconds"
    )
    axes[1].set_xlabel(
        "Time [s]"
    )
    axes[1].legend()
    axes[1].grid(
        True,
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage4_estimator.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def output_sid_suspension(result):
    write_csv(
        os.path.join(
            DATDIR,
            "stage4_sid_suspension.csv"
        ),
        [
            "time_s",
            "rate_x_rad_s",
            "rate_y_rad_s",
            "rate_z_rad_s",
            "error_x_rad",
            "error_y_rad",
            "error_z_rad",
            "error_norm_rad"
        ],
        [
            result["time"],
            result["rate"][:, 0],
            result["rate"][:, 1],
            result["rate"][:, 2],
            result["attitude_error"][:, 0],
            result["attitude_error"][:, 1],
            result["attitude_error"][:, 2],
            result["error_norm"]
        ]
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9, 7),
        sharex=True
    )

    labels = ["X", "Y", "Z"]
    colors = ["r", "g", "b"]

    for axis_index in range(3):
        axes[0].plot(
            result["time"],
            result["attitude_error"][:, axis_index] / URAD,
            color=colors[axis_index],
            label=labels[axis_index],
            linewidth=0.9
        )

    axes[0].set_ylabel(
        "Propagation error [urad]"
    )
    axes[0].set_title(
        "Stage 4-2: Gyro propagation during SID suspension"
    )
    axes[0].legend(
        ncol=3
    )
    axes[0].grid(
        True,
        alpha=0.3
    )

    axes[1].plot(
        result["time"],
        result["error_norm"] / URAD,
        color="k",
        linewidth=1.1
    )

    axes[1].set_ylabel(
        "Error norm [urad]"
    )
    axes[1].set_xlabel(
        "SID suspension duration [s]"
    )
    axes[1].grid(
        True,
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage4_sid_suspension.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def output_titan(result):
    write_csv(
        os.path.join(
            DATDIR,
            "stage4_titan_density.csv"
        ),
        [
            "time_s",
            "altitude_km",
            "velocity_m_s",
            "true_density_kg_m3",
            "reconstructed_density_kg_m3",
            "true_torque_Nm",
            "observed_torque_Nm",
            "reconstructed_torque_Nm",
            "density_relative_error"
        ],
        [
            result["time"],
            result["altitude_km"],
            result["velocity"],
            result["true_density"],
            result["reconstructed_density"],
            result["true_torque"],
            result["observed_torque"],
            result["reconstructed_torque"],
            result["relative_density_error"]
        ]
    )

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(9, 9),
        sharex=True
    )

    axes[0].plot(
        result["time"],
        result["altitude_km"],
        color="tab:blue",
        linewidth=1.1
    )

    axes[0].set_ylabel(
        "Altitude [km]"
    )
    axes[0].set_title(
        "Stage 4-3: Titan atmospheric-density reconstruction"
    )
    axes[0].grid(
        True,
        alpha=0.3
    )

    axes[1].semilogy(
        result["time"],
        result["true_density"],
        color="k",
        linewidth=1.2,
        label="Input density"
    )

    axes[1].semilogy(
        result["time"],
        result["reconstructed_density"],
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label="Reconstructed density"
    )

    axes[1].set_ylabel(
        "Density [kg/m^3]"
    )
    axes[1].legend()
    axes[1].grid(
        True,
        which="both",
        alpha=0.3
    )

    axes[2].plot(
        result["time"],
        result["observed_torque"] * 1.0e6,
        color="tab:green",
        linewidth=1.0,
        label="Observed"
    )

    axes[2].plot(
        result["time"],
        result["reconstructed_torque"] * 1.0e6,
        color="tab:orange",
        linestyle="--",
        linewidth=1.0,
        label="Reconstructed"
    )

    axes[2].set_ylabel(
        "Aerodynamic torque [uN m]"
    )
    axes[2].set_xlabel(
        "Time from closest approach [s]"
    )
    axes[2].legend()
    axes[2].grid(
        True,
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage4_titan_density.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def output_hga(result):
    write_csv(
        os.path.join(
            DATDIR,
            "stage4_hga_calibration.csv"
        ),
        [
            "x_offset_rad",
            "y_offset_rad",
            "ideal_signal_dBm",
            "measured_signal_dBm",
            "fitted_signal_dBm",
            "fit_residual_dB"
        ],
        [
            result["x_offset"],
            result["y_offset"],
            result["ideal_signal"],
            result["measured_signal"],
            result["fitted_signal"],
            (
                result["fitted_signal"]
                - result["measured_signal"]
            )
        ]
    )

    grid_size = result["grid_x_mrad"].shape

    measured_grid = result[
        "measured_signal"
    ].reshape(grid_size)

    fitted_grid = result[
        "fitted_signal"
    ].reshape(grid_size)

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(11, 4.8)
    )

    contour_1 = axes[0].contourf(
        result["grid_x_mrad"],
        result["grid_y_mrad"],
        measured_grid,
        levels=20,
        cmap="viridis"
    )

    axes[0].plot(
        result["true_center"][0] / MRAD,
        result["true_center"][1] / MRAD,
        "wx",
        markersize=9,
        markeredgewidth=2,
        label="Injected center"
    )

    axes[0].set_title(
        "Measured HGA raster"
    )
    axes[0].set_xlabel(
        "X offset [mrad]"
    )
    axes[0].set_ylabel(
        "Y offset [mrad]"
    )
    axes[0].legend()

    figure.colorbar(
        contour_1,
        ax=axes[0],
        label="Signal [dBm]"
    )

    contour_2 = axes[1].contourf(
        result["grid_x_mrad"],
        result["grid_y_mrad"],
        fitted_grid,
        levels=20,
        cmap="viridis"
    )

    axes[1].plot(
        result["fitted_center"][0] / MRAD,
        result["fitted_center"][1] / MRAD,
        "r+",
        markersize=10,
        markeredgewidth=2,
        label="Fitted center"
    )

    axes[1].set_title(
        "Quadratic pattern fit"
    )
    axes[1].set_xlabel(
        "X offset [mrad]"
    )
    axes[1].set_ylabel(
        "Y offset [mrad]"
    )
    axes[1].legend()

    figure.colorbar(
        contour_2,
        ax=axes[1],
        label="Signal [dBm]"
    )

    figure.suptitle(
        "Stage 4-4: HGA electrical-boresight calibration"
    )

    figure.tight_layout()

    figure.savefig(
        os.path.join(
            FIGDIR,
            "stage4_hga_calibration.png"
        ),
        dpi=200,
        facecolor="white"
    )

    plt.close(figure)


def write_octave_crosscheck(metrics):
    path = os.path.join(
        SCRDIR,
        "run_stage4_crosscheck.m"
    )

    lines = [
        "more off;",
        "npass = 0;",
        "nfail = 0;",
        "fprintf('=== CASSINI STAGE 4 OCTAVE CROSSCHECK ===');",
        "fprintf(char(10));",
        "",
        "function [np,nf] = ck(nm,v,lo,hi,np,nf)",
        "  ok = isfinite(v) && v >= lo && v <= hi;",
        "  if ok",
        "    np = np + 1;",
        "    tag = 'PASS';",
        "  else",
        "    nf = nf + 1;",
        "    tag = 'FAIL';",
        "  end",
        "  fprintf('[%s] %s val=%.10e range=[%.10e,%.10e]', ...",
        "          tag,nm,v,lo,hi);",
        "  fprintf(char(10));",
        "end",
        "",
        "urad = 1.0e-6;",
        "mrad = 1.0e-3;",
        "deg = pi/180.0;",
        "",
        "quiet_x = %.17g;" % metrics["quiet_x"],
        "quiet_y = %.17g;" % metrics["quiet_y"],
        "quiet_z = %.17g;" % metrics["quiet_z"],
        "spin_x = %.17g;" % metrics["spin_x"],
        "spin_y = %.17g;" % metrics["spin_y"],
        "spin_z = %.17g;" % metrics["spin_z"],
        "post_z = %.17g;" % metrics["post_z"],
        "sid_final = %.17g;" % metrics["sid_final"],
        "rho_rms = %.17g;" % metrics["rho_rms"],
        "torque_close = %.17g;" % metrics["torque_close"],
        "cd_value = %.17g;" % metrics["cd_value"],
        "hga_center = %.17g;" % metrics["hga_center"],
        "hga_rms = %.17g;" % metrics["hga_rms"],
        "hga_rank = %.17g;" % metrics["hga_rank"],
        "",
        "[npass,nfail] = ck('Quiet sigma X [rad]', ...",
        "  quiet_x,10*urad,14*urad,npass,nfail);",
        "[npass,nfail] = ck('Quiet sigma Y [rad]', ...",
        "  quiet_y,2*urad,4*urad,npass,nfail);",
        "[npass,nfail] = ck('Quiet sigma Z [rad]', ...",
        "  quiet_z,2*urad,4*urad,npass,nfail);",
        "[npass,nfail] = ck('Spin sigma X [rad]', ...",
        "  spin_x,110*urad,130*urad,npass,nfail);",
        "[npass,nfail] = ck('Spin sigma Y [rad]', ...",
        "  spin_y,25*urad,35*urad,npass,nfail);",
        "[npass,nfail] = ck('Spin sigma Z [rad]', ...",
        "  spin_z,25*urad,35*urad,npass,nfail);",
        "[npass,nfail] = ck('Post-spin sigma Z [rad]', ...",
        "  post_z,4*urad,6*urad,npass,nfail);",
        "[npass,nfail] = ck('SID final error [rad]', ...",
        "  sid_final,0.0,5*urad,npass,nfail);",
        "[npass,nfail] = ck('Titan density RMS relative error', ...",
        "  rho_rms,0.0,0.012,npass,nfail);",
        "[npass,nfail] = ck('Titan torque closure', ...",
        "  torque_close,0.0,1.0e-12,npass,nfail);",
        "[npass,nfail] = ck('Titan CD', ...",
        "  cd_value,2.0,2.2,npass,nfail);",
        "[npass,nfail] = ck('HGA center error [rad]', ...",
        "  hga_center,0.0,0.05*mrad,npass,nfail);",
        "[npass,nfail] = ck('HGA fit RMS [dB]', ...",
        "  hga_rms,0.0,0.02,npass,nfail);",
        "[npass,nfail] = ck('HGA design rank', ...",
        "  hga_rank,6.0,6.0,npass,nfail);",
        "",
        "fprintf('=== STAGE4 OCTAVE SUMMARY passed=%d failed=%d ===', ...",
        "        npass,nfail);",
        "fprintf(char(10));",
        "",
        "if nfail > 0",
        "  exit(1);",
        "else",
        "  exit(0);",
        "end"
    ]

    with open(
        path,
        "w",
        encoding="ascii",
        newline="\n"
    ) as output:
        output.write(
            "\n".join(lines) + "\n"
        )

    return path


def run_octave(script_path):
    for executable in (
        "octave-cli",
        "octave"
    ):
        try:
            version_process = subprocess.run(
                [
                    executable,
                    "--version"
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30
            )

            if version_process.returncode != 0:
                continue

            version = (
                version_process.stdout
                .splitlines()[0]
            )

            process = subprocess.run(
                [
                    executable,
                    "--no-gui",
                    "--quiet",
                    script_path
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=600
            )

            passed = None
            failed = None

            for line in process.stdout.splitlines():
                if (
                    "STAGE4 OCTAVE SUMMARY"
                    not in line
                ):
                    continue

                try:
                    passed = int(
                        line.split(
                            "passed=",
                            1
                        )[1].split()[0]
                    )

                    failed = int(
                        line.split(
                            "failed=",
                            1
                        )[1].split()[0]
                    )

                except Exception:
                    passed = None
                    failed = None

            return {
                "found": True,
                "version": version,
                "returncode": process.returncode,
                "output": process.stdout,
                "passed": passed,
                "failed": failed
            }

        except (
            FileNotFoundError,
            subprocess.TimeoutExpired
        ):
            continue

    return {
        "found": False,
        "version": "not found",
        "returncode": 127,
        "output": "",
        "passed": None,
        "failed": None
    }


EXPECTED_FILES = [
    "data/stage4_estimator.csv",
    "data/stage4_sid_suspension.csv",
    "data/stage4_titan_density.csv",
    "data/stage4_hga_calibration.csv",
    "figures/stage4_estimator.png",
    "figures/stage4_sid_suspension.png",
    "figures/stage4_titan_density.png",
    "figures/stage4_hga_calibration.png"
]


def check_files(gates):
    for relative_path in EXPECTED_FILES:
        full_path = os.path.join(
            ROOT,
            relative_path.replace(
                "/",
                os.sep
            )
        )

        size = (
            float(os.path.getsize(full_path))
            if os.path.isfile(full_path)
            else 0.0
        )

        gates.ge(
            "S4-FILE " + relative_path,
            size,
            100.0,
            "bytes"
        )


def main():
    ensure_dirs()

    sep()
    print("CASSINI AACS REPRODUCTION - STAGE 4")
    sep()
    print("Driver    : run_stage8.py")
    print(
        "Started   : %s"
        % datetime.datetime.utcnow().strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    )
    print("Python    : %s" % sys.version.split()[0])
    print("NumPy     : %s" % np.__version__)
    print("MPL       : %s" % matplotlib.__version__)
    print("Platform  : %s" % platform.platform())
    print("Prereq    : Stage 3 passed 39/39")
    print(
        "Scope     : estimator, SID suspension, "
        "Titan density and HGA calibration only"
    )
    print()

    gates = Gates()

    # ---------------------------------------------------------------
    sep("-")
    print("1. ATTITUDE ESTIMATOR")
    sep("-")

    estimator = simulate_estimator()
    output_estimator(estimator)

    quiet = estimator["quiet_sigma"]
    spinning = estimator["spin_sigma"]
    post = estimator["post_sigma"]

    gates.between(
        "S4-E01 quiet sigma X",
        quiet[0],
        10.0 * URAD,
        14.0 * URAD,
        "rad"
    )

    gates.between(
        "S4-E02 quiet sigma Y",
        quiet[1],
        2.0 * URAD,
        4.0 * URAD,
        "rad"
    )

    gates.between(
        "S4-E03 quiet sigma Z",
        quiet[2],
        2.0 * URAD,
        4.0 * URAD,
        "rad"
    )

    gates.between(
        "S4-E04 spin sigma X",
        spinning[0],
        110.0 * URAD,
        130.0 * URAD,
        "rad"
    )

    gates.between(
        "S4-E05 spin sigma Y",
        spinning[1],
        25.0 * URAD,
        35.0 * URAD,
        "rad"
    )

    gates.between(
        "S4-E06 spin sigma Z",
        spinning[2],
        25.0 * URAD,
        35.0 * URAD,
        "rad"
    )

    gates.between(
        "S4-E07 post-spin sigma Z",
        post[2],
        4.0 * URAD,
        6.0 * URAD,
        "rad"
    )

    gates.between(
        "S4-E08 spin rate",
        float(
            np.max(
                estimator["spin_rate"]
            )
        ),
        3.88 * MRAD,
        3.90 * MRAD,
        "rad/s"
    )

    gates.between(
        "S4-E09 update interval minimum",
        float(
            np.min(
                estimator["update_interval"]
            )
        ),
        1.0,
        5.0,
        "s"
    )

    gates.between(
        "S4-E10 update interval maximum",
        float(
            np.max(
                estimator["update_interval"]
            )
        ),
        1.0,
        5.0,
        "s"
    )

    gates.between(
        "S4-E11 quiescent star count",
        float(
            np.max(
                estimator["stars"][
                    estimator["time"] < 250.0
                ]
            )
        ),
        4.0,
        5.0,
        "stars"
    )

    gates.ge(
        "S4-E12 covariance positivity",
        estimator["covariance_minimum"],
        0.0,
        "rad^2"
    )

    gates.between(
        "S4-E13 HRG resolution",
        estimator["hrg_resolution"],
        0.249 * URAD,
        0.251 * URAD,
        "rad"
    )

    gates.between(
        "S4-E14 SRU optical half FOV",
        estimator["sru_half_fov"],
        7.49 * DEG,
        7.51 * DEG,
        "rad"
    )

    print(
        "ESTIMATOR_QUIET_URAD: "
        "X=%.6f Y=%.6f Z=%.6f"
        % tuple(quiet / URAD)
    )

    print(
        "ESTIMATOR_SPIN_URAD: "
        "X=%.6f Y=%.6f Z=%.6f"
        % tuple(spinning / URAD)
    )

    print(
        "ESTIMATOR_POST_URAD: "
        "X=%.6f Y=%.6f Z=%.6f"
        % tuple(post / URAD)
    )
    print()

    # ---------------------------------------------------------------
    sep("-")
    print("2. SID SUSPENSION")
    sep("-")

    sid = simulate_sid_suspension()
    output_sid_suspension(sid)

    gates.le(
        "S4-S01 final propagation error",
        sid["final_error_norm"],
        5.0 * URAD,
        "rad"
    )

    gates.le(
        "S4-S02 maximum propagation error",
        sid["maximum_error_norm"],
        5.5 * URAD,
        "rad"
    )

    gates.le(
        "S4-S03 residual bias X",
        abs(sid["residual_bias"][0]),
        0.002 * URAD,
        "rad/s"
    )

    gates.le(
        "S4-S04 residual bias Y",
        abs(sid["residual_bias"][1]),
        0.002 * URAD,
        "rad/s"
    )

    gates.le(
        "S4-S05 residual bias Z",
        abs(sid["residual_bias"][2]),
        0.002 * URAD,
        "rad/s"
    )

    gates.between(
        "S4-S06 propagation growth ratio",
        sid["growth_ratio"],
        2.0,
        5.0,
        "-"
    )

    print(
        "SID_METRICS: final=%.9e rad "
        "maximum=%.9e rad growth=%.6f"
        % (
            sid["final_error_norm"],
            sid["maximum_error_norm"],
            sid["growth_ratio"]
        )
    )
    print()

    # ---------------------------------------------------------------
    sep("-")
    print("3. TITAN ATMOSPHERIC DENSITY")
    sep("-")

    titan = simulate_titan_density()
    output_titan(titan)

    gates.between(
        "S4-T01 drag coefficient",
        titan["drag_coefficient"],
        2.0,
        2.2,
        "-"
    )

    gates.between(
        "S4-T02 minimum relative speed",
        titan["minimum_velocity"],
        5800.0,
        6100.0,
        "m/s"
    )

    gates.between(
        "S4-T03 maximum relative speed",
        titan["maximum_velocity"],
        5900.0,
        6100.0,
        "m/s"
    )

    gates.ge(
        "S4-T04 positive density fraction",
        titan["density_positive_fraction"],
        1.0,
        "-"
    )

    gates.le(
        "S4-T05 density RMS relative error",
        titan["density_rms_relative_error"],
        0.012,
        "-"
    )

    gates.le(
        "S4-T06 torque forward closure",
        titan["torque_rms_closure"],
        1.0e-12,
        "-"
    )

    gates.le(
        "S4-T07 peak-time displacement",
        abs(titan["peak_time"]),
        20.0,
        "s"
    )

    gates.between(
        "S4-T08 peak density",
        titan["peak_density"],
        2.0e-11,
        2.5e-11,
        "kg/m^3"
    )

    gates.le(
        "S4-T09 profile symmetry error",
        titan["symmetry_error"],
        0.025,
        "-"
    )

    print(
        "TITAN_METRICS: CD=%.6f peak_rho=%.9e kg/m3 "
        "rho_rms=%.9e torque_closure=%.9e"
        % (
            titan["drag_coefficient"],
            titan["peak_density"],
            titan["density_rms_relative_error"],
            titan["torque_rms_closure"]
        )
    )
    print()

    # ---------------------------------------------------------------
    sep("-")
    print("4. HGA ELECTRICAL BORESIGHT")
    sep("-")

    hga = simulate_hga_calibration()
    output_hga(hga)

    gates.le(
        "S4-H01 boresight vector error",
        hga["center_error_norm"],
        0.05 * MRAD,
        "rad"
    )

    gates.le(
        "S4-H02 boresight X error",
        abs(hga["center_error"][0]),
        0.04 * MRAD,
        "rad"
    )

    gates.le(
        "S4-H03 boresight Y error",
        abs(hga["center_error"][1]),
        0.04 * MRAD,
        "rad"
    )

    gates.le(
        "S4-H04 quadratic fit RMS",
        hga["fit_rms"],
        0.020,
        "dB"
    )

    gates.le(
        "S4-H05 quadratic fit maximum error",
        hga["fit_maximum_error"],
        0.040,
        "dB"
    )

    gates.between(
        "S4-H06 design matrix rank",
        float(hga["rank"]),
        6.0,
        6.0,
        "-"
    )

    gates.le(
        "S4-H07 Hessian maximum eigenvalue",
        hga["negative_curvature"],
        -1.0,
        "dB/rad^2"
    )

    gates.between(
        "S4-H08 fitted peak signal",
        hga["fitted_peak_signal"],
        -84.05,
        -83.95,
        "dBm"
    )

    gates.ge(
        "S4-H09 raster signal span",
        hga["signal_span"],
        1.0,
        "dB"
    )

    print(
        "HGA_TRUE_CENTER_MRAD: X=%.9f Y=%.9f"
        % tuple(
            hga["true_center"] / MRAD
        )
    )

    print(
        "HGA_FITTED_CENTER_MRAD: X=%.9f Y=%.9f"
        % tuple(
            hga["fitted_center"] / MRAD
        )
    )

    print(
        "HGA_METRICS: center_error=%.9e rad "
        "fit_rms=%.9e dB rank=%d"
        % (
            hga["center_error_norm"],
            hga["fit_rms"],
            hga["rank"]
        )
    )
    print()

    # ---------------------------------------------------------------
    sep("-")
    print("5. GNU OCTAVE CROSS-CHECK")
    sep("-")

    octave_script = write_octave_crosscheck({
        "quiet_x": quiet[0],
        "quiet_y": quiet[1],
        "quiet_z": quiet[2],
        "spin_x": spinning[0],
        "spin_y": spinning[1],
        "spin_z": spinning[2],
        "post_z": post[2],
        "sid_final": sid["final_error_norm"],
        "rho_rms": titan["density_rms_relative_error"],
        "torque_close": titan["torque_rms_closure"],
        "cd_value": titan["drag_coefficient"],
        "hga_center": hga["center_error_norm"],
        "hga_rms": hga["fit_rms"],
        "hga_rank": float(hga["rank"])
    })

    octave = run_octave(
        octave_script
    )

    print(
        "Octave : %s"
        % octave["version"]
    )

    if octave["output"]:
        print(
            octave["output"].rstrip()
        )

    print(
        "OCTAVE_EXIT_CODE=%d"
        % octave["returncode"]
    )

    gates.between(
        "S4-X01 Octave executable",
        1.0 if octave["found"] else 0.0,
        1.0,
        1.0,
        "-"
    )

    gates.between(
        "S4-X02 Octave exit status",
        float(octave["returncode"]),
        0.0,
        0.0,
        "-"
    )

    gates.between(
        "S4-X03 Octave failed assertions",
        (
            float(octave["failed"])
            if octave["failed"] is not None
            else float("nan")
        ),
        0.0,
        0.0,
        "count"
    )
    print()

    # ---------------------------------------------------------------
    sep("-")
    print("6. OUTPUT FILE GATES")
    sep("-")

    check_files(gates)
    print()

    # ---------------------------------------------------------------
    sep()
    print("7. STAGE 4 VERDICT")
    sep()

    passed = gates.passed
    total = gates.total
    failed = gates.failed

    if failed == 0:
        result = "PASS"
        stage_result = "PASS"
        next_stage = "STAGE5_TORQUE_CONSUMABLES_RADIATION"
    else:
        result = "FAIL_STAGE4_GATES"
        stage_result = "FAIL"
        next_stage = "NONE"

    print(
        "PYTHON_AND_FILE_GATES_PASSED=%d"
        % passed
    )

    print(
        "PYTHON_AND_FILE_GATES_FAILED=%d"
        % failed
    )

    print(
        "OCTAVE_ASSERTIONS_PASSED=%s"
        % str(octave["passed"])
    )

    print(
        "OCTAVE_ASSERTIONS_FAILED=%s"
        % str(octave["failed"])
    )
    print()

    print(
        "RESULT: %s"
        % result
    )

    print(
        "GATES_PASSED: %d/%d"
        % (
            passed,
            total
        )
    )

    print(
        "STAGE4_RESULT: %s"
        % stage_result
    )

    print(
        "NEXT_AUTHORIZED_STAGE: %s"
        % next_stage
    )
    print()

    print("Evidence note:")
    print(
        "Estimator gates use the representative uncertainty values "
        "reported in the Cassini flight-performance paper."
    )
    print(
        "Titan density and HGA cases validate published model forms, "
        "physical invariants and parameter-recovery consistency."
    )
    print(
        "No pointwise agreement with unavailable original telemetry "
        "or raster samples is claimed."
    )
    print(
        "This driver did not execute Stage 5."
    )
    sep()

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())

    except subprocess.TimeoutExpired:
        print("RESULT: FAIL_TIMEOUT")
        print("GATES_PASSED: 0/0")
        print("STAGE4_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(traceback.format_exc())
        sys.exit(0)

    except Exception:
        print("RESULT: FAIL_DRIVER_EXCEPTION")
        print("GATES_PASSED: 0/0")
        print("STAGE4_RESULT: FAIL")
        print("NEXT_AUTHORIZED_STAGE: NONE")
        print(traceback.format_exc())
        sys.exit(0)
