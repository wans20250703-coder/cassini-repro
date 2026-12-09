#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage1.py

Stage 1 driver for the Cassini AACS reproduction project (SRS v2.0, Phase 2
entry gate: physical-invariant unit tests before any closed-loop control
code is written).

What this file does on every CI run:
  1. Writes the Stage 1 MATLAB/Octave source files to disk under src/,
     tests/, scripts/ (overwriting any previous copies -- do not hand-edit
     the generated .m files, edit the strings in this driver instead).
  2. Runs the Stage 1 Octave unit-test suite (scripts/run_all_stage1.m) and
     captures its full stdout/stderr.
  3. Performs an independent second-implementation cross-check in pure
     Python/NumPy of the two purely-algebraic results (wheel momentum
     envelope, SOI engine Isp / ignition-mass reconstruction) so that the
     Octave and Python numbers can be compared directly.
  4. Prints one combined, self-contained report to stdout, which the
     workflow redirects into reports/latest.txt.

Scope of Stage 1 (acceptance gates exercised here):
  G10  quaternion norm conservation            < 1e-9
  G28  inertial angular-momentum conservation  rel. err < 1e-3
  G20  wheel saturation limits                 30 N.m.s / 2250 rpm
  G24  per-wheel torque limit                  0.1 N.m
  GEO  wheel-geometry invariants               54.7356 deg cone, 120 deg skew
  G9b  SOI Isp / ignition mass reconstruction  320-330 s  (algebraic, A2)

NOT in Stage 1 (deferred to Stage 2/3): RWAC / BOB / TVC control laws,
flexible-appendage and slosh dynamics, EKB estimator, Titan flyby, HGA
con-scan. See SRS v2.0 Sections 6-8.

Target platforms for the generated .m code: GNU Octave (headless CI) and
MATLAB R2015a on Chinese Windows. Constraint rules CR-01..CR-09 of the SRS
are enforced: single-quoted strings only, no implicit expansion, no
chained func(...).field indexing, no toolbox dependency, fixed-step RK4.
"""

import os
import sys
import subprocess
import textwrap
import platform
import datetime

import numpy as np


# ----------------------------------------------------------------------
# 0.  Generated MATLAB / Octave source files
# ----------------------------------------------------------------------

FILES = {}

# ------------------------- src/params_paper.m -------------------------
FILES['src/params_paper.m'] = r"""
function p = params_paper()
% PARAMS_PAPER  Parameters taken verbatim from AIAA 2005-6269 [P-level].
%
% Evidence level [P] = stated explicitly in the source paper text.
% Every field carries a 'src' note in the companion provenance function
% params_provenance(). Do not put reconstructed values here; they belong
% in params_recon().
%
% Units: SI throughout (kg, m, s, rad, N, N.m, Hz).

p = struct();

% ---- mass and propulsion (paper pp. 6-8, 14) ----
p.m_launch      = 5574.0;      % kg, launch mass
p.m_dry         = 2442.0;      % kg, dry mass
p.m_bip         = 3000.0;      % kg, bipropellant (NTO 1869 + MMH 1131)
p.m_nto         = 1869.0;      % kg
p.m_mmh         = 1131.0;      % kg
p.m_hydrazine   = 132.0;       % kg
p.m_helium      = 9.0;         % kg
p.m_probe       = 320.0;       % kg, Huygens probe
p.F_main        = 445.0;       % N, main engine thrust
p.a_main_early  = 0.08;        % m/s^2, early-cruise main engine accel
p.a_rcs         = 0.000723;    % m/s^2, thruster accel

% ---- thruster force vs tank blow-down (paper p. 14) ----
p.F_thr_launch  = 0.97;        % N, at launch
p.F_thr_soi     = 0.75;        % N, at SOI
p.F_thr_relay   = 0.69;        % N, at probe relay

% ---- SOI burn (paper p. 6) ----
p.dV_soi        = 626.17;      % m/s
p.t_soi         = 96.0*60.0;   % s, approximately 96 minutes

% ---- reaction wheel geometry (paper p. 10, Fig. 4) ----
p.rwa_cone_deg  = acosd(1.0/sqrt(3.0));   % 54.7356 deg from +Z

% ---- controller frequency-domain specs (paper pp. 15-16) ----
p.bw_rwac       = 0.0299;      % Hz
p.gm_rwac_db    = 10.0;        % dB
p.pm_rwac_deg   = 30.0;        % deg
p.err_rwac      = 40.0e-6;     % rad, per-axis control error requirement

p.bw_bob        = 0.15;        % Hz
p.gm_bob_db     = 18.0;        % dB
p.pm_bob_deg    = 25.0;        % deg

p.bw_tvc        = 0.23;        % Hz
p.gm_tvc_db     = 9.0;         % dB
p.pm_tvc_deg    = 30.0;        % deg
p.f_tvc_roll    = 0.3;         % Hz, roll-off filter
p.zeta_tvc_roll = 0.5;         % -

p.bw_rcsdv      = 0.07;        % Hz
p.gm_rcsdv_db   = 15.0;        % dB
p.pm_rcsdv_deg  = 35.0;        % deg

% ---- dead-bands (paper pp. 14-15) ----
p.db_earthpoint = [2.0e-3; 2.0e-3; 2.0e-3];  % rad, Earth-point dead-band
p.wds_step      = 200.0e-6;    % rad, walking dead-band step
p.wds_nmax      = 5;           % -, max walking steps
p.t_bias_max    = 20.0*60.0;   % s, worst-case wheel bias duration

% ---- flexible appendages (paper p. 8) ----
p.f_mag1        = 0.7;         % Hz, magnetometer boom fundamental
p.f_mag2        = 4.0;         % Hz, second mode
p.zeta_mag_lo   = 0.002;       % -
p.zeta_mag_hi   = 0.010;       % -
p.f_rpws1       = 0.13;        % Hz, RPWS antenna fundamental
p.f_rpws2       = 0.86;        % Hz
p.zeta_rpws     = 0.002;       % -
p.L_mag         = 11.0;        % m, magnetometer boom length

% ---- propellant slosh (paper p. 8) ----
p.f_slosh_hi_lo = 0.05;        % Hz, high-g slosh lower bound at 50% fill
p.f_slosh_hi_hi = 0.14;        % Hz, high-g slosh upper bound at 50% fill
p.zeta_slosh_design = 0.10;    % -, conservative design value
p.zeta_slosh_est    = 0.35;    % -, paper estimate
p.f_slosh_lo_50a= 0.002;       % Hz, low-g slosh at 50% fill
p.f_slosh_lo_50b= 0.004;       % Hz
p.f_slosh_lo_10a= 0.004;       % Hz, low-g slosh at 10% fill
p.f_slosh_lo_10b= 0.007;       % Hz

% ---- sensors (paper pp. 13, 16) ----
p.sru_fov_deg   = 7.5;         % deg, half-angle of +-7.5 x +-7.5 FOV
p.sru_stray_deg = 30.0;        % deg, stray-light exclusion radius
p.ssa_fov_deg   = 32.0;        % deg, half-angle
p.hrg_res       = 0.25e-6;     % rad, gyro resolution
p.acc_sf        = 2.02033e-3;  % m/s per DN
p.acc_bias      = 2.7e-3;      % m/s^2

% ---- environment (paper pp. 3-4) ----
p.I_solar       = 1353.0;      % W/m^2 at 1 AU
p.c_light       = 2.997925e8;  % m/s
p.mu_titan      = 8.9782e12;   % m^3/s^2
p.R_titan       = 2575.0e3;    % m

% ---- pointing requirements, Table 1 (paper p. 12) ----
p.hga_ctrl_X    = 3.2e-3;      % rad, radial 99%
p.hga_ctrl_Ka   = 2.0e-3;      % rad
p.hga_ctrl_Ku   = 4.6e-3;      % rad
p.hga_ctrl_S    = 6.0e-3;      % rad
p.sci_ctrl      = 2.0e-3;      % rad, science inertial pointing control
p.sci_know      = 1.0e-3;      % rad, science inertial pointing knowledge

% stability requirement, 2-sigma per axis, [window_s, urad]
p.stab_tbl = [   0.5,    4.0; ...
                 1.0,    8.0; ...
                 5.0,   36.0; ...
                22.0,  100.0; ...
               100.0,  160.0; ...
               900.0,  200.0; ...
              1200.0,  220.0; ...
              3600.0,  280.0];

% ---- physical constants ----
p.g0            = 9.80665;     % m/s^2, standard gravity
"""

# -------------------------- src/params_doc.m --------------------------
FILES['src/params_doc.m'] = r"""
function p = params_doc()
% PARAMS_DOC  Parameters from the rewritten Parts 2/3/4 documents [D-level].
%
% Evidence level [D] = given by the supplied rewritten/abridged document
% set, not contradicted by the original paper text, but without a direct
% page-level citation in the original. These values MUST be reported as
% [D] in the final reproduction report. Where a [D] value conflicts with
% a [P] value, the conflict-resolution rules of SRS v2.0 Section 1.3
% apply and the [P] value wins.

p = struct();

% ---- reaction wheels (Part 2 Sec 3.4, Part 4 Sec 3.1) ----
p.H_wheel_max   = 30.0;                    % N.m.s per wheel  [D]
p.rpm_wheel_max = 2250.0;                  % rpm              [D]
p.w_wheel_max   = 2250.0*2.0*pi/60.0;      % rad/s = 235.6194 rad/s
p.T_wheel_max   = 0.1;                     % N.m per wheel    [D]
p.n_wheel_prime = 3;                       % prime wheels     [D]
p.n_wheel_total = 4;                       % incl. backup     [D]

% ---- SOI burn (Part 3 Sec 4.3.1) ----
p.m_prop_soi    = 800.0;       % kg of bipropellant consumed during SOI [D]

% ---- TVC in-flight margins (Part 3 Sec 4.3.2) ----
p.gm_tvc_flight_db  = 10.0;    % dB, ">10 dB" observed
p.pm_tvc_flight_deg = 40.0;    % deg, ">40 deg" observed
p.zeta_slosh_flight = 0.10;    % -, observed damping exceeded this

% ---- RWAC in-flight pointing (Part 3 Sec 4.1.1) ----
p.rwac_err_flight_3s = 15.0e-6;   % rad, 3-sigma per axis
p.rwac_jitter_1s     = 2.0e-6;    % rad, 1-second window
p.slew_rate_lo       = 0.05;      % deg/s
p.slew_rate_hi       = 0.15;      % deg/s

% ---- RCS dead-band family (Part 3 Sec 4.2.1) ----
p.db_tight      = 0.5e-3;      % rad, tight dead-band for dV
p.db_wide       = 40.0e-3;     % rad, wide dead-band for cruise

% ---- Huygens probe separation (Part 3 Sec 4.2.2) ----
p.probe_sep_v   = 0.39;        % m/s, relative separation velocity
p.probe_sep_spin= 8.1;         % rpm, probe spin rate

% ---- IRU (Part 3 Sec 4.4.2) ----
p.hrg_bias_stab = 0.001*pi/180.0/3600.0;   % rad/s, 0.001 deg/hr

% ---- Titan flybys (Part 4 Table 1) ----
% columns: [altitude_m, peak_aero_torque_Nm]
p.titan_TA      = [1174.0e3, 0.045];
p.titan_TB      = [1192.0e3, 0.042];
p.titan_TC      = [1577.0e3, 0.005];   % reported as "< 0.005"
p.V_rel_titan   = 6.0e3;       % m/s
p.C_D_titan     = 2.2;         % -

% ---- HGA (Part 4 Sec 3.3) ----
p.hpbw_X        = 0.6*pi/180.0;    % rad, 10.47 mrad
p.hpbw_Ka       = 0.16*pi/180.0;   % rad, 2.79 mrad
p.hga_bore_res  = 0.5e-3;          % rad, calibration residual
p.hga_loss_X_db = 0.1;             % dB, resulting pointing loss
p.R_hga         = 2.0;             % m, 4-m diameter reflector

% ---- constraint monitor (Part 4 Sec 3.5) ----
p.sun_keepout   = 20.0*pi/180.0;   % rad, optical instrument keep-out cone

% ---- environment (Part 4 Sec 3.1.1) ----
p.R_saturn_au   = 9.5;             % AU
p.srp_ratio_sat = 1.0/90.0;        % SRP reduction factor at Saturn
p.desat_days_lo = 1.0;             % days
p.desat_days_hi = 3.0;             % days
"""

# ------------------------- src/params_recon.m -------------------------
FILES['src/params_recon.m'] = r"""
function p = params_recon()
% PARAMS_RECON  Reconstructed / assumed values [R-level]. NOT flight truth.
%
% Every field here is either (a) algebraically derived from [P] or [D]
% values, or (b) an engineering convention adopted by this reproduction
% because the source material does not determine it uniquely. Each entry
% carries a provenance string so the final report can state exactly how
% it was obtained. Nothing in this file may be presented as a measured
% Cassini flight parameter.

p = struct();
pd = params_doc();
pp = params_paper();

% ---- wheel rotor inertia: J = Hmax / wmax  (SRS 5.2) ----
p.J_wheel = pd.H_wheel_max / pd.w_wheel_max;        % 0.12732 kg.m^2
p.J_wheel_src = 'derived: H_wheel_max / w_wheel_max (SRS 5.2)';

% ---- spacecraft inertia tensor ----
% The source material gives no numerical inertia tensor. The values below
% are a placeholder consistent with a 6.8 m x 4 m, ~4.5 t stack and are
% used ONLY to exercise the dynamics integrator in Stage 1. Stage 3 will
% replace this with a value reconstructed from the frequency-domain specs
% (SRS 4.8 / FR-24). Flagged [R] everywhere it is reported.
p.I_sc = [8810.0,  0.0,    0.0; ...
             0.0, 8383.0,  0.0; ...
             0.0,    0.0, 4721.0];
p.I_sc_src = 'PLACEHOLDER [R], not from paper; to be reconstructed in Stage 3';

% ---- main engine specific impulse, from SOI energy balance (SRS 5.1) ----
% Isp = F*t / (m_prop * g0)
p.Isp_main = pp.F_main*pp.t_soi/(pd.m_prop_soi*pp.g0);
p.Isp_main_src = 'derived: F*t/(m_prop*g0), SRS 5.1';

% ---- wheel azimuth convention ----
% Original Fig. 4 is unavailable. This reproduction adopts: three prime
% wheels at the paper's 54.7356 deg cone half-angle about +Z, equally
% spaced 120 deg in azimuth, with wheel 1 transverse component along +Y.
p.rwa_azimuth_deg = [90.0, 210.0, 330.0];
p.rwa_azimuth_src = 'CONVENTION [R]: Fig.4 unavailable; 120 deg spacing, wheel 1 along +Y';

% ---- integrator ----
p.dt_default = 0.125;          % s, 8 Hz fixed-step RK4 (CR-09)
p.dt_fast    = 0.0625;         % s, 16 Hz for TVC / BOB branches
p.dt_src = 'CONVENTION [R]: fixed-step RK4 for Octave/MATLAB parity';
"""

# -------------------------- src/quat_norm.m ---------------------------
FILES['src/quat_norm.m'] = r"""
function qn = quat_norm(q)
% QUAT_NORM  Normalise a quaternion to unit length.
%
% Convention (SRS v2.0 Section 3): q = [q1 q2 q3 q4]', q4 is the SCALAR
% part, and q rotates the J2000 inertial frame into the body frame B.
%
% Input : q  4x1 quaternion (need not be unit)
% Output: qn 4x1 unit quaternion with the same sign as q

n = sqrt(q(1)*q(1) + q(2)*q(2) + q(3)*q(3) + q(4)*q(4));
if n < eps
    error('quat_norm:zero', 'Quaternion has (near) zero norm.');
end
qn = q / n;
"""

# -------------------------- src/quat_mult.m ---------------------------
FILES['src/quat_mult.m'] = r"""
function q = quat_mult(a, b)
% QUAT_MULT  Hamilton product q = a (x) b, scalar-last convention.
%
% With a = [av; a4] and b = [bv; b4]:
%   qv = a4*bv + b4*av + cross(av, bv)
%   q4 = a4*b4 - dot(av, bv)
%
% Composition rule used throughout this project (SRS 3):
%   q_AC = quat_mult(q_AB, q_BC)
%
% Inputs : a, b  4x1 quaternions
% Output : q     4x1 product

av = a(1:3);
bv = b(1:3);
a4 = a(4);
b4 = b(4);

qv = a4*bv + b4*av + [av(2)*bv(3) - av(3)*bv(2); ...
                      av(3)*bv(1) - av(1)*bv(3); ...
                      av(1)*bv(2) - av(2)*bv(1)];
q4 = a4*b4 - (av(1)*bv(1) + av(2)*bv(2) + av(3)*bv(3));

q = [qv; q4];
"""

# -------------------------- src/quat_conj.m ---------------------------
FILES['src/quat_conj.m'] = r"""
function qc = quat_conj(q)
% QUAT_CONJ  Quaternion conjugate (inverse for unit quaternions).
%
% Input : q  4x1 quaternion, scalar-last
% Output: qc 4x1 conjugate [-qv; q4]

qc = [-q(1); -q(2); -q(3); q(4)];
"""

# -------------------------- src/quat_to_dcm.m -------------------------
FILES['src/quat_to_dcm.m'] = r"""
function C = quat_to_dcm(q)
% QUAT_TO_DCM  Direction cosine matrix from quaternion, scalar-last.
%
% Returns C such that  v_body = C * v_inertial  for the quaternion
% convention of SRS v2.0 Section 3 (q maps J2000 -> body).
%
% Input : q  4x1 unit quaternion
% Output: C  3x3 orthonormal matrix, det(C) = +1

q1 = q(1);  q2 = q(2);  q3 = q(3);  q4 = q(4);

C = zeros(3,3);
C(1,1) = q1*q1 - q2*q2 - q3*q3 + q4*q4;
C(1,2) = 2.0*(q1*q2 + q3*q4);
C(1,3) = 2.0*(q1*q3 - q2*q4);
C(2,1) = 2.0*(q1*q2 - q3*q4);
C(2,2) = -q1*q1 + q2*q2 - q3*q3 + q4*q4;
C(2,3) = 2.0*(q2*q3 + q1*q4);
C(3,1) = 2.0*(q1*q3 + q2*q4);
C(3,2) = 2.0*(q2*q3 - q1*q4);
C(3,3) = -q1*q1 - q2*q2 + q3*q3 + q4*q4;
"""

# -------------------------- src/quat_err.m ----------------------------
FILES['src/quat_err.m'] = r"""
function [th, qe] = quat_err(q, qc)
% QUAT_ERR  Small-angle attitude error between current and commanded.
%
% qe = quat_conj(qc) (x) q   (error of body w.r.t. commanded frame)
% th = 2 * qe(1:3) * sign(qe(4))    [rad], valid for small errors
%
% Inputs : q   4x1 current attitude quaternion
%          qc  4x1 commanded attitude quaternion
% Outputs: th  3x1 small-angle error vector [rad]
%          qe  4x1 error quaternion

qe = quat_mult(quat_conj(qc), q);
s = 1.0;
if qe(4) < 0.0
    s = -1.0;
end
th = 2.0 * s * qe(1:3);
"""

# ------------------------ src/quat_kinematics.m -----------------------
FILES['src/quat_kinematics.m'] = r"""
function qdot = quat_kinematics(q, w)
% QUAT_KINEMATICS  Quaternion rate, qdot = 0.5 * Omega(w) * q.
%
% Scalar-last convention, w is the body-frame angular rate [rad/s].
% Equivalent to qdot = 0.5 * quat_mult([w; 0], q) for this convention.
%
% Inputs : q  4x1 quaternion, w 3x1 body rate [rad/s]
% Output : qdot 4x1 quaternion derivative

wx = w(1);  wy = w(2);  wz = w(3);

Om = [  0.0,   wz,  -wy,   wx; ...
       -wz,   0.0,   wx,   wy; ...
        wy,  -wx,   0.0,   wz; ...
       -wx,  -wy,  -wz,  0.0];

qdot = 0.5 * (Om * q);
"""

# -------------------------- src/rwa_geom.m ----------------------------
FILES['src/rwa_geom.m'] = r"""
function [T, info] = rwa_geom()
% RWA_GEOM  Reaction wheel spin-axis geometry, body frame.
%
% Three prime wheels on a cone of half-angle acos(1/sqrt(3)) = 54.7356 deg
% about the +Z body axis (paper p. 10), equally spaced 120 deg in azimuth.
% The azimuth phasing is a reproduction CONVENTION [R] because the original
% Figure 4 is not available (see params_recon.rwa_azimuth_src).
%
% Output:
%   T     3x3 matrix whose COLUMNS are the unit spin axes u1, u2, u3 in
%         body coordinates. Body momentum from wheel momenta h (3x1):
%             H_body = T * h
%         Wheel torques from a commanded body torque Tb (3x1):
%             t_wheel = pinv(T) * Tb     (see rwa_alloc)
%   info  struct with cone angle, azimuths and derived envelopes.

pr = params_recon();
pd = params_doc();

cone = acos(1.0/sqrt(3.0));            % rad, 54.7356 deg
az   = pr.rwa_azimuth_deg * pi/180.0;  % rad

T = zeros(3,3);
for k = 1:3
    T(1,k) = sin(cone)*cos(az(k));
    T(2,k) = sin(cone)*sin(az(k));
    T(3,k) = cos(cone);
end

info = struct();
info.cone_rad = cone;
info.cone_deg = cone*180.0/pi;
info.az_deg   = pr.rwa_azimuth_deg;

% momentum envelope along +Z: all three wheels at saturation
info.H_env_z  = 3.0*pd.H_wheel_max*cos(cone);
% transverse envelope: two wheels contribute sin(cone) each
info.H_env_t  = 2.0*pd.H_wheel_max*sin(cone);
info.T_env_z  = 3.0*pd.T_wheel_max*cos(cone);
info.T_env_t  = 2.0*pd.T_wheel_max*sin(cone);
"""

# -------------------------- src/rwa_alloc.m ---------------------------
FILES['src/rwa_alloc.m'] = r"""
function [tw, sat] = rwa_alloc(Tb, T, Tmax)
% RWA_ALLOC  Distribute a commanded body torque to three wheels.
%
% With three wheels and three axes, T is square and invertible, so the
% minimum-norm pseudo-inverse reduces to the exact inverse. Per-wheel
% torque is then clipped at Tmax (gate G24) and the saturation flag is
% raised when clipping occurs.
%
% Inputs : Tb   3x1 commanded body torque [N.m]
%          T    3x3 wheel axis matrix from rwa_geom (columns = axes)
%          Tmax scalar per-wheel torque limit [N.m]
% Outputs: tw   3x1 per-wheel torque command about its own spin axis [N.m]
%          sat  logical, true if any wheel was clipped
%
% Sign convention: a positive wheel torque tw(k) spins the wheel up along
% +u_k, so the reaction on the body is -T*tw. The caller (dyn_rigid) uses
% the reaction form.

tw = T \ Tb;

sat = false;
for k = 1:3
    if tw(k) > Tmax
        tw(k) = Tmax;
        sat = true;
    elseif tw(k) < -Tmax
        tw(k) = -Tmax;
        sat = true;
    end
end
"""

# ------------------------- src/rwa_momentum.m -------------------------
FILES['src/rwa_momentum.m'] = r"""
function [H_body, h, viol] = rwa_momentum(wheel_rate, T, Jw, Hmax)
% RWA_MOMENTUM  Wheel momenta and body-frame wheel momentum vector.
%
% Inputs : wheel_rate 3x1 wheel spin rates about their own axes [rad/s]
%          T          3x3 wheel axis matrix (columns = unit spin axes)
%          Jw         scalar rotor inertia [kg.m^2]
%          Hmax       scalar per-wheel momentum limit [N.m.s]  (gate G20)
% Outputs: H_body     3x1 wheel momentum in body axes [N.m.s]
%          h          3x1 per-wheel scalar momentum [N.m.s]
%          viol       logical, true if any |h(k)| exceeds Hmax

h = Jw * wheel_rate(:);
H_body = T * h;

viol = false;
for k = 1:3
    if abs(h(k)) > Hmax
        viol = true;
    end
end
"""

# -------------------------- src/dyn_rigid.m ---------------------------
FILES['src/dyn_rigid.m'] = r"""
function xdot = dyn_rigid(~, x, u, cfg)
% DYN_RIGID  Rigid-body attitude dynamics with three reaction wheels.
%
% State x (10x1):
%   x(1:4)   q, body attitude quaternion (scalar-last, J2000 -> body)
%   x(5:7)   w, body angular rate [rad/s]
%   x(8:10)  wheel spin rates about their own axes [rad/s]
%
% Input u (3x1): per-wheel torque command about its own axis [N.m],
%                already saturated by rwa_alloc.
%
% cfg fields: I (3x3 inertia), Iinv (3x3), T (3x3 wheel axes),
%             Jw (rotor inertia), Text (3x1 external body torque [N.m]).
%
% Equations (paper Sec. IV.E / SRS FR-01):
%   H_w   = T * Jw * wheel_rate
%   I*wdot + w x (I*w + H_w) = T_ext - T*u
%   wheel_rate_dot = u / Jw
%   qdot = 0.5 * Omega(w) * q
%
% The -T*u term is the reaction torque of the wheels on the body, so that
% with T_ext = 0 the total inertial angular momentum is conserved (G28).

q  = x(1:4);
w  = x(5:7);
wr = x(8:10);

Hw = cfg.T * (cfg.Jw * wr);

Iw = cfg.I * w;
gyro = [w(2)*(Iw(3) + Hw(3)) - w(3)*(Iw(2) + Hw(2)); ...
        w(3)*(Iw(1) + Hw(1)) - w(1)*(Iw(3) + Hw(3)); ...
        w(1)*(Iw(2) + Hw(2)) - w(2)*(Iw(1) + Hw(1))];

Treact = -(cfg.T * u(:));

wdot = cfg.Iinv * (cfg.Text(:) + Treact - gyro);
wrdot = u(:) / cfg.Jw;
qdot = quat_kinematics(q, w);

xdot = [qdot; wdot; wrdot];
"""

# --------------------------- src/rk4_step.m ---------------------------
FILES['src/rk4_step.m'] = r"""
function xn = rk4_step(fh, t, x, dt, u, cfg)
% RK4_STEP  One fixed-step classical Runge-Kutta 4 step.
%
% Fixed step is mandated by CR-09 so that Octave and MATLAB R2015a produce
% bit-comparable trajectories without depending on any ODE suite.
%
% Inputs : fh  function handle f(t, x, u, cfg) -> xdot
%          t   current time [s], x state, dt step [s], u input, cfg config
% Output : xn  state at t+dt
%
% The quaternion block (states 1:4) is re-normalised after the step to keep
% the norm drift at round-off level (gate G10).

k1 = fh(t,          x,              u, cfg);
k2 = fh(t + dt/2.0, x + dt/2.0*k1,  u, cfg);
k3 = fh(t + dt/2.0, x + dt/2.0*k2,  u, cfg);
k4 = fh(t + dt,     x + dt*k3,      u, cfg);

xn = x + (dt/6.0)*(k1 + 2.0*k2 + 2.0*k3 + k4);

if numel(xn) >= 4
    xn(1:4) = quat_norm(xn(1:4));
end
"""

# ------------------------- src/sim_stage1.m ---------------------------
FILES['src/sim_stage1.m'] = r"""
function out = sim_stage1(opt)
% SIM_STAGE1  Torque-free / wheel-torque rigid-body simulation driver.
%
% Used by the Stage 1 invariant tests. No control law is closed here; the
% wheel torque is an open-loop profile supplied by the caller, because
% Stage 1 only validates kinematics, dynamics, geometry and conservation
% laws (SRS Phase 2 entry gate).
%
% opt fields (all optional, defaults shown):
%   .tf        60.0     final time [s]
%   .dt        0.125    step [s]
%   .w0        [0.01; -0.02; 0.015]  initial body rate [rad/s]
%   .q0        [0;0;0;1]
%   .wr0       [0;0;0]  initial wheel rates [rad/s]
%   .u         [0;0;0]  constant per-wheel torque [N.m]
%   .Text      [0;0;0]  external body torque [N.m]
%
% out fields: t, q, w, wr, H_in (inertial total momentum), Hmag, qnorm.

p  = params_paper();
pd = params_doc();
pr = params_recon();

if nargin < 1
    opt = struct();
end
if ~isfield(opt, 'tf');   opt.tf   = 60.0;                      end
if ~isfield(opt, 'dt');   opt.dt   = pr.dt_default;             end
if ~isfield(opt, 'w0');   opt.w0   = [0.01; -0.02; 0.015];      end
if ~isfield(opt, 'q0');   opt.q0   = [0.0; 0.0; 0.0; 1.0];      end
if ~isfield(opt, 'wr0');  opt.wr0  = [0.0; 0.0; 0.0];           end
if ~isfield(opt, 'u');    opt.u    = [0.0; 0.0; 0.0];           end
if ~isfield(opt, 'Text'); opt.Text = [0.0; 0.0; 0.0];           end

[T, ~] = rwa_geom();

cfg = struct();
cfg.I    = pr.I_sc;
cfg.Iinv = inv(pr.I_sc);
cfg.T    = T;
cfg.Jw   = pr.J_wheel;
cfg.Text = opt.Text(:);

n = floor(opt.tf/opt.dt) + 1;
t  = zeros(n,1);
qh = zeros(n,4);
wh = zeros(n,3);
rh = zeros(n,3);
Hh = zeros(n,3);
Hm = zeros(n,1);
qn = zeros(n,1);

x = [quat_norm(opt.q0(:)); opt.w0(:); opt.wr0(:)];

for k = 1:n
    tk = (k-1)*opt.dt;
    q  = x(1:4);
    w  = x(5:7);
    wr = x(8:10);

    Hw = cfg.T * (cfg.Jw * wr);
    Hb = cfg.I*w + Hw;                 % total momentum, body axes
    C  = quat_to_dcm(q);               % body = C * inertial
    Hi = C' * Hb;                      % total momentum, inertial axes

    t(k)    = tk;
    qh(k,:) = q';
    wh(k,:) = w';
    rh(k,:) = wr';
    Hh(k,:) = Hi';
    Hm(k)   = sqrt(Hi(1)^2 + Hi(2)^2 + Hi(3)^2);
    qn(k)   = sqrt(q(1)^2 + q(2)^2 + q(3)^2 + q(4)^2);

    if k < n
        x = rk4_step(@dyn_rigid, tk, x, opt.dt, opt.u(:), cfg);
    end
end

out = struct();
out.t     = t;
out.q     = qh;
out.w     = wh;
out.wr    = rh;
out.H_in  = Hh;
out.Hmag  = Hm;
out.qnorm = qn;
out.cfg   = cfg;
"""

# ------------------------- tests/test_quat.m --------------------------
FILES['tests/test_quat.m'] = r"""
function r = test_quat()
% TEST_QUAT  Unit tests for the quaternion utilities.
%
% Checks: identity element, conjugate inverse, DCM orthonormality and
% determinant, DCM/quaternion consistency against a known 90 deg rotation,
% small-angle error extraction, and kinematics against an analytic
% constant-rate spin.

r = tr_new('test_quat');

% --- identity ---
qi = [0;0;0;1];
q  = quat_norm([0.1; -0.3; 0.2; 0.9]);
r = tr_add(r, 'identity_right', max(abs(quat_mult(q, qi) - q)), 1e-15);
r = tr_add(r, 'identity_left',  max(abs(quat_mult(qi, q) - q)), 1e-15);

% --- conjugate gives identity ---
qq = quat_mult(q, quat_conj(q));
r = tr_add(r, 'conj_inverse', max(abs(qq - qi)), 1e-14);

% --- DCM orthonormal, det = +1 ---
C = quat_to_dcm(q);
r = tr_add(r, 'dcm_orthonormal', max(max(abs(C*C' - eye(3)))), 1e-13);
r = tr_add(r, 'dcm_det', abs(det(C) - 1.0), 1e-13);

% --- known rotation: 90 deg about +Z maps inertial +X to body -Y ---
a = 90.0*pi/180.0;
qz = [0; 0; sin(a/2); cos(a/2)];
Cz = quat_to_dcm(qz);
vb = Cz*[1;0;0];
r = tr_add(r, 'rot90_z', max(abs(vb - [0;-1;0])), 1e-14);

% --- composition consistency: C(a(x)b) = C(b)*C(a) is NOT assumed; we
%     verify instead that rotating twice by 45 deg equals once by 90 deg ---
q45 = [0; 0; sin(pi/8); cos(pi/8)];
q90 = quat_mult(q45, q45);
r = tr_add(r, 'compose_45_45', max(abs(abs(q90) - abs(qz))), 1e-14);

% --- small-angle error extraction ---
th_true = [1.0e-4; -2.0e-4; 3.0e-4];
dq = quat_norm([th_true/2.0; 1.0]);
qc = quat_norm([0.2; 0.1; -0.3; 0.9]);
qa = quat_mult(qc, dq);
th = quat_err(qa, qc);
r = tr_add(r, 'small_angle_err', max(abs(th - th_true)), 1e-9);

% --- kinematics vs analytic constant-rate spin about +Z ---
wz = 0.01;
dt = 0.125;
tf = 100.0;
n  = round(tf/dt);
qk = [0;0;0;1];
for k = 1:n
    qk = rk4_step(@(tt,xx,uu,cc) quat_kinematics(xx, [0;0;wz]), ...
                  (k-1)*dt, qk, dt, [], []);
end
ang = wz*tf;
qex = [0; 0; sin(ang/2); cos(ang/2)];
r = tr_add(r, 'kinematics_vs_analytic', max(abs(qk - qex)), 1e-10);
"""

# ------------------------ tests/test_rwa_geom.m -----------------------
FILES['tests/test_rwa_geom.m'] = r"""
function r = test_rwa_geom()
% TEST_RWA_GEOM  Wheel geometry invariants and envelope checks (GEO, G20, G24).

r = tr_new('test_rwa_geom');

pd = params_doc();
pr = params_recon();
[T, info] = rwa_geom();

% --- each column is a unit vector ---
e = 0.0;
for k = 1:3
    e = max(e, abs(norm(T(:,k)) - 1.0));
end
r = tr_add(r, 'axes_unit_norm', e, 1e-14);

% --- each axis makes 54.7356 deg with +Z ---
e = 0.0;
for k = 1:3
    ang = acos(T(3,k))*180.0/pi;
    e = max(e, abs(ang - 54.7356));
end
r = tr_add(r, 'cone_angle_54p7356_deg', e, 1.0e-4);

% --- pairwise azimuth separation 120 deg -> dot product identical ---
d12 = T(:,1)'*T(:,2);
d23 = T(:,2)'*T(:,3);
d31 = T(:,3)'*T(:,1);
r = tr_add(r, 'pairwise_symmetry', max([abs(d12-d23), abs(d23-d31)]), 1e-14);

% --- T is invertible (three wheels span three axes) ---
r = tr_add(r, 'T_rank_full', abs(rank(T) - 3.0), 1e-12);
r = tr_add(r, 'T_cond_reasonable', 0.0, 0.0, cond(T) < 10.0);

% --- analytic sum of axes = 3*cos(cone) along +Z ---
s = T(:,1) + T(:,2) + T(:,3);
r = tr_add(r, 'axis_sum_transverse_zero', max(abs(s(1:2))), 1e-14);
r = tr_add(r, 'axis_sum_z', abs(s(3) - 3.0/sqrt(3.0)), 1e-14);

% --- momentum envelope (G20) ---
r = tr_add(r, 'H_env_z_51p96', abs(info.H_env_z - 51.9615), 1e-3);
r = tr_add(r, 'H_env_transverse_48p99', abs(info.H_env_t - 48.9898), 1e-3);

% --- torque envelope (G24) ---
r = tr_add(r, 'T_env_z_0p1732', abs(info.T_env_z - 0.17320), 1e-5);
r = tr_add(r, 'T_env_transverse_0p1633', abs(info.T_env_t - 0.16330), 1e-5);

% --- rotor inertia consistency, J = Hmax/wmax ---
r = tr_add(r, 'J_wheel_0p12732', abs(pr.J_wheel - 0.1273240), 1e-6);

% --- allocation round-trip: command inside envelope is reproduced ---
Tb = [0.05; -0.04; 0.06];
[tw, sat] = rwa_alloc(Tb, T, pd.T_wheel_max);
r = tr_add(r, 'alloc_no_sat_inside_envelope', 0.0, 0.0, ~sat);
r = tr_add(r, 'alloc_roundtrip', max(abs(T*tw - Tb)), 1e-13);

% --- allocation saturates outside envelope and flags it ---
Tb2 = [1.0; 0.0; 0.0];
[tw2, sat2] = rwa_alloc(Tb2, T, pd.T_wheel_max);
r = tr_add(r, 'alloc_sat_flag', 0.0, 0.0, sat2);
r = tr_add(r, 'alloc_sat_clip', max(abs(tw2)) - pd.T_wheel_max, 1e-15);

% --- momentum limit detection (G20) ---
wsat = pd.H_wheel_max/pr.J_wheel;
[~, ~, viol_a] = rwa_momentum([wsat*0.99; 0; 0], T, pr.J_wheel, pd.H_wheel_max);
[~, ~, viol_b] = rwa_momentum([wsat*1.01; 0; 0], T, pr.J_wheel, pd.H_wheel_max);
r = tr_add(r, 'Hlimit_no_false_alarm', 0.0, 0.0, ~viol_a);
r = tr_add(r, 'Hlimit_detects_violation', 0.0, 0.0, viol_b);

% --- wheel rate at saturation equals 2250 rpm ---
rpm = wsat*60.0/(2.0*pi);
r = tr_add(r, 'sat_rate_2250_rpm', abs(rpm - pd.rpm_wheel_max), 1e-9);
"""

# ------------------------ tests/test_rigid.m --------------------------
FILES['tests/test_rigid.m'] = r"""
function r = test_rigid()
% TEST_RIGID  Rigid-body dynamics invariants (G10, G28) and wheel coupling.

r = tr_new('test_rigid');

pr = params_recon();
pd = params_doc();

% ---------- case 1: torque-free, no wheels ----------
o1 = struct();
o1.tf = 200.0;
o1.dt = 0.125;
o1.w0 = [0.01; -0.02; 0.015];
s1 = sim_stage1(o1);

% G10 quaternion norm
r = tr_add(r, 'G10_quat_norm_torque_free', max(abs(s1.qnorm - 1.0)), 1e-9);

% G28 inertial momentum magnitude conservation
rel1 = max(abs(s1.Hmag - s1.Hmag(1)))/s1.Hmag(1);
r = tr_add(r, 'G28_Hmag_rel_torque_free', rel1, 1e-3);

% G28 strong form: each inertial component conserved
cmp1 = 0.0;
for j = 1:3
    cmp1 = max(cmp1, max(abs(s1.H_in(:,j) - s1.H_in(1,j))));
end
r = tr_add(r, 'G28_H_vector_torque_free', cmp1/s1.Hmag(1), 1e-3);

% kinetic energy conservation (torque-free rigid body)
I = pr.I_sc;
T0 = 0.5*(s1.w(1,:)*I*s1.w(1,:)');
Tn = 0.5*(s1.w(end,:)*I*s1.w(end,:)');
r = tr_add(r, 'energy_rel_torque_free', abs(Tn-T0)/T0, 1e-6);

% ---------- case 2: wheel torque applied, still no external torque ----------
o2 = struct();
o2.tf = 300.0;
o2.dt = 0.125;
o2.w0 = [0.0; 0.0; 0.0];
o2.u  = [0.02; -0.015; 0.01];
s2 = sim_stage1(o2);

r = tr_add(r, 'G10_quat_norm_wheels', max(abs(s2.qnorm - 1.0)), 1e-9);

rel2 = max(abs(s2.Hmag - s2.Hmag(1)));
% initial total momentum is zero here, so use an absolute tolerance scaled
% by the momentum the wheels exchange with the body
Hscale = max(s2.Hmag) + 1.0e-12;
r = tr_add(r, 'G28_Hmag_abs_wheels', rel2/max(Hscale, 1.0), 1e-6);

% the body must spin up opposite to the wheels
wr_end = s2.wr(end,:)';
[T, ~] = rwa_geom();
Hw_end = T*(pr.J_wheel*wr_end);
Hb_end = pr.I_sc*s2.w(end,:)';
r = tr_add(r, 'momentum_exchange_opposite', ...
           norm(Hb_end + Hw_end)/max(norm(Hw_end), 1e-12), 1e-6);

% wheel rate integrates exactly: wr = u*t/Jw
wr_pred = o2.u*o2.tf/pr.J_wheel;
r = tr_add(r, 'wheel_rate_integration', ...
           max(abs(wr_end - wr_pred))/max(abs(wr_pred)), 1e-9);

% ---------- case 3: external torque changes momentum as expected ----------
o3 = struct();
o3.tf = 100.0;
o3.dt = 0.125;
o3.w0 = [0.0; 0.0; 0.0];
o3.Text = [0.0; 0.0; 1.0e-3];
s3 = sim_stage1(o3);

% with zero initial rate and a small constant body-Z torque, the inertial
% momentum magnitude should grow as |Text|*t to first order
pred = 1.0e-3*o3.tf;
got  = s3.Hmag(end);
r = tr_add(r, 'ext_torque_momentum_growth', abs(got - pred)/pred, 1e-3);

% ---------- case 4: step-size convergence of RK4 ----------
oA = o1; oA.dt = 0.125; oA.tf = 50.0;
oB = o1; oB.dt = 0.0625; oB.tf = 50.0;
sA = sim_stage1(oA);
sB = sim_stage1(oB);
dq = max(abs(sA.q(end,:) - sB.q(end,:)));
r = tr_add(r, 'rk4_step_convergence', dq, 1e-10);
"""

# ------------------------ tests/test_params.m -------------------------
FILES['tests/test_params.m'] = r"""
function r = test_params()
% TEST_PARAMS  Parameter-library consistency and the SOI algebraic
% cross-checks of SRS Section 5 (gates G9b and the HGA beam-shape check).

r = tr_new('test_params');

p  = params_paper();
pd = params_doc();
pr = params_recon();

% --- paper cone angle matches the analytic value ---
r = tr_add(r, 'cone_angle_paper', abs(p.rwa_cone_deg - 54.735610), 1e-5);

% --- mass book-keeping: dry + propellants + probe <= launch mass ---
tot = p.m_dry + p.m_bip + p.m_hydrazine + p.m_helium;
r = tr_add(r, 'mass_budget_closes', 0.0, 0.0, tot <= p.m_launch + 1.0);
r = tr_add(r, 'mass_budget_residual_kg', abs(p.m_launch - tot), 20.0);

% --- bipropellant split sums to the stated total ---
r = tr_add(r, 'biprop_split', abs(p.m_nto + p.m_mmh - p.m_bip), 1e-9);

% --- G9b: Isp reconstructed from F*t/(m*g0) lands in the NTO/MMH band ---
Isp = pr.Isp_main;
r = tr_add(r, 'G9b_Isp_lower_320', 0.0, 0.0, Isp > 320.0);
r = tr_add(r, 'G9b_Isp_upper_330', 0.0, 0.0, Isp < 330.0);

% --- G9: Tsiolkovsky closure. Solve for ignition mass m0 such that
%     dV = Isp*g0*ln(m0/(m0-mp)) equals the published 626.17 m/s ---
mp = pd.m_prop_soi;
ve = Isp*p.g0;
m0 = mp/(1.0 - exp(-p.dV_soi/ve));
dV_check = ve*log(m0/(m0 - mp));
r = tr_add(r, 'G9_tsiolkovsky_closure', abs(dV_check - p.dV_soi)/p.dV_soi, 2e-3);
r = tr_add(r, 'G9_ignition_mass_plausible', 0.0, 0.0, ...
           (m0 > 4000.0) && (m0 < 5000.0));

% --- the naive constant-mass result must NOT match (documents the v1.0 bug) ---
dV_naive = p.F_main*p.t_soi/m0;
r = tr_add(r, 'G9_constant_mass_is_wrong', 0.0, 0.0, ...
           abs(dV_naive - p.dV_soi) > 100.0);

% --- HGA beam shape: k = 3 dB / (HPBW/2)^2, X-band loss at 0.5 mrad ---
kX = 3.0/((pd.hpbw_X/2.0)^2);
lossX = kX*(pd.hga_bore_res^2);
r = tr_add(r, 'HGA_X_loss_under_0p1_dB', 0.0, 0.0, lossX < pd.hga_loss_X_db);

% --- wheel momentum / rate / torque triple is self-consistent ---
Jw = pd.H_wheel_max/pd.w_wheel_max;
r = tr_add(r, 'J_consistency', abs(Jw - pr.J_wheel), 1e-12);
alpha = pd.T_wheel_max/Jw;
t_spinup = pd.w_wheel_max/alpha;
r = tr_add(r, 'wheel_spinup_time_s', abs(t_spinup - 300.0), 1.0);

% --- stability requirement table is monotone in window length ---
mono = true;
for k = 2:size(p.stab_tbl,1)
    if p.stab_tbl(k,1) <= p.stab_tbl(k-1,1)
        mono = false;
    end
    if p.stab_tbl(k,2) < p.stab_tbl(k-1,2)
        mono = false;
    end
end
r = tr_add(r, 'stability_table_monotone', 0.0, 0.0, mono);

% --- dead-band family ordering ---
r = tr_add(r, 'deadband_ordering', 0.0, 0.0, ...
           (pd.db_tight < p.db_earthpoint(1)) && ...
           (p.db_earthpoint(1) < pd.db_wide));

% --- thruster blow-down is monotonically decreasing ---
r = tr_add(r, 'thruster_blowdown_monotone', 0.0, 0.0, ...
           (p.F_thr_launch > p.F_thr_soi) && (p.F_thr_soi > p.F_thr_relay));

% --- Titan gravity gradient is a small correction to aero torque (SRS 5.4) ---
rTA = pd.R_titan_dummy_guard();
"""

# ----------------------- tests/test_titan_gg.m ------------------------
FILES['tests/test_titan_gg.m'] = r"""
function r = test_titan_gg()
% TEST_TITAN_GG  Gravity-gradient vs aerodynamic torque magnitude check
% for the TA flyby (SRS Section 5.4, gate G29). Pure algebra, no dynamics.

r = tr_new('test_titan_gg');

p  = params_paper();
pd = params_doc();
pr = params_recon();

alt = pd.titan_TA(1);
Taero = pd.titan_TA(2);

rr = p.R_titan + alt;                 % m, radius from Titan centre
k  = 3.0*p.mu_titan/(rr^3);           % 1/s^2

% worst-case gravity-gradient magnitude for a diagonal inertia:
% |T_GG| <= 0.5 * k * (Imax - Imin)
I = pr.I_sc;
Imax = max([I(1,1), I(2,2), I(3,3)]);
Imin = min([I(1,1), I(2,2), I(3,3)]);
Tgg = 0.5*k*(Imax - Imin);

ratio = Tgg/Taero;

r = tr_add(r, 'TA_radius_3749_km', abs(rr/1000.0 - 3749.0), 1.0);
r = tr_add(r, 'G29_GG_is_small_correction', 0.0, 0.0, ...
           (ratio > 0.005) && (ratio < 0.10));
r = tr_add(r, 'G29_aero_dominates', 0.0, 0.0, Taero > 10.0*Tgg);

% TA peak torque must be inside the wheel transverse torque envelope
[~, info] = rwa_geom();
r = tr_add(r, 'TA_torque_within_wheel_envelope', 0.0, 0.0, ...
           Taero < info.T_env_t);
r = tr_add(r, 'TA_torque_margin_ratio', 0.0, 0.0, ...
           (Taero/info.T_env_t) < 0.5);

% TB altitude is higher than TA, so its torque should be lower
r = tr_add(r, 'TB_lower_than_TA', 0.0, 0.0, pd.titan_TB(2) <= pd.titan_TA(2));
% TC is 400 km higher again and reported an order of magnitude lower
r = tr_add(r, 'TC_much_lower', 0.0, 0.0, pd.titan_TC(2) < 0.2*pd.titan_TA(2));
"""

# --------------------------- tests/tr_new.m ---------------------------
FILES['tests/tr_new.m'] = r"""
function r = tr_new(name)
% TR_NEW  Create an empty test-result accumulator.
%
% Minimal hand-rolled harness: no xUnit, no toolbox, works identically in
% GNU Octave and MATLAB R2015a (CR-04).

r = struct();
r.name  = name;
r.cases = {};
r.vals  = [];
r.tols  = [];
r.pass  = [];
"""

# --------------------------- tests/tr_add.m ---------------------------
FILES['tests/tr_add.m'] = r"""
function r = tr_add(r, label, val, tol, cond)
% TR_ADD  Record one assertion.
%
% Two modes:
%   tr_add(r, label, val, tol)        -> passes when val <= tol
%   tr_add(r, label, 0, 0, cond)      -> passes when cond is true
%
% Inputs : r struct from tr_new, label char, val numeric, tol numeric,
%          cond logical (optional)

if nargin < 5
    ok = (val <= tol);
else
    ok = logical(cond);
end

n = numel(r.cases) + 1;
r.cases{n} = label;
r.vals(n)  = val;
r.tols(n)  = tol;
r.pass(n)  = ok;
"""

# -------------------------- tests/tr_print.m --------------------------
FILES['tests/tr_print.m'] = r"""
function [np, nf] = tr_print(r)
% TR_PRINT  Print one test block and return pass/fail counts.

np = 0;
nf = 0;
fprintf('--- %s ---\n', r.name);
for k = 1:numel(r.cases)
    if r.pass(k)
        tag = 'PASS';
        np = np + 1;
    else
        tag = 'FAIL';
        nf = nf + 1;
    end
    fprintf('  [%s] %-38s val=%.6e tol=%.6e\n', ...
            tag, r.cases{k}, r.vals(k), r.tols(k));
end
fprintf('  subtotal: %d passed, %d failed\n\n', np, nf);
"""

# --------------------- scripts/run_all_stage1.m -----------------------
FILES['scripts/run_all_stage1.m'] = r"""
% RUN_ALL_STAGE1  Stage 1 regression entry point (Octave / MATLAB R2015a).
%
% Executes every Stage 1 unit test, prints a per-assertion log and a final
% summary line that the Python driver parses. Exits with a non-zero status
% in Octave batch mode when any assertion fails.

more off;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'src'));
addpath(fullfile(root, 'tests'));

fprintf('=== Cassini AACS reproduction, Stage 1 regression ===\n');
if exist('OCTAVE_VERSION', 'builtin')
    fprintf('engine: GNU Octave %s\n\n', OCTAVE_VERSION);
else
    v = ver('MATLAB');
    fprintf('engine: MATLAB %s\n\n', v.Version);
end

tot_p = 0;
tot_f = 0;

blocks = {@test_quat, @test_rwa_geom, @test_rigid, @test_params, @test_titan_gg};

for b = 1:numel(blocks)
    fh = blocks{b};
    try
        rb = fh();
        [np, nf] = tr_print(rb);
        tot_p = tot_p + np;
        tot_f = tot_f + nf;
    catch err
        fprintf('--- %s ---\n', func2str(fh));
        fprintf('  [FAIL] BLOCK RAISED: %s\n', err.message);
        if isfield(err, 'stack') && numel(err.stack) > 0
            for s = 1:min(5, numel(err.stack))
                fprintf('         at %s line %d\n', ...
                        err.stack(s).name, err.stack(s).line);
            end
        end
        fprintf('  subtotal: 0 passed, 1 failed\n\n');
        tot_f = tot_f + 1;
    end
end

fprintf('=== STAGE1 SUMMARY passed=%d failed=%d ===\n', tot_p, tot_f);

if exist('OCTAVE_VERSION', 'builtin')
    if tot_f > 0
        exit(1);
    else
        exit(0);
    end
end
"""

# ---------------------- scripts/plot_stage1.m -------------------------
FILES['scripts/plot_stage1.m'] = r"""
% PLOT_STAGE1  Stage 1 diagnostic figures (200 dpi PNG into figures/).
%
% Three diagnostics only; the real reproduction figures (F01-F21) start in
% Stage 3. Guarded so that a headless CI run still produces files, while a
% desktop MATLAB session keeps the windows open (CR-06).

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'src'));
figdir = fullfile(root, 'figures');
if ~exist(figdir, 'dir')
    mkdir(figdir);
end

headless = true;
if usejava_safe()
    headless = false;
end

% --- 1. torque-free rate history and momentum conservation ---
o = struct();
o.tf = 600.0;
o.dt = 0.125;
o.w0 = [0.01; -0.02; 0.015];
s = sim_stage1(o);

f1 = figure('visible', 'off');
subplot(3,1,1);
plot(s.t, s.w(:,1)*1e3, 'b-', s.t, s.w(:,2)*1e3, '