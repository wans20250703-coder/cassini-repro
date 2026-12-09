function p = cas_prm()
% CAS_PRM  Cassini reproduction parameter baseline.
% Evidence tags: P = paper, D = supplied document, R = reconstructed.

p = struct();

% Physical constants
p.g0 = 9.80665;
p.deg = pi / 180.0;

% Spacecraft and propulsion
p.m_launch = 5574.0;
p.m_dry = 2442.0;
p.m_bip = 3000.0;
p.F_me = 445.0;
p.t_soi = 96.0 * 60.0;
p.dv_soi = 626.17;
p.mp_soi = 800.0;

% Isp and ignition mass reconstructed from F, t, mp, dV.
p.isp_me = p.F_me * p.t_soi / (p.mp_soi * p.g0);
p.ve_me = p.isp_me * p.g0;
p.m0_soi = p.mp_soi / (1.0 - exp(-p.dv_soi / p.ve_me));
p.mdot_me = p.F_me / p.ve_me;

% Reaction wheel geometry and limits
p.rw_ang = acos(1.0 / sqrt(3.0));
p.rw_hmax = 30.0;
p.rw_rpmmax = 2250.0;
p.rw_wmax = p.rw_rpmmax * 2.0 * pi / 60.0;
p.rw_tmax = 0.1;
p.rw_j = p.rw_hmax / p.rw_wmax;

% Reconstructed spacecraft inertia tensor placeholder (flagged R)
p.I = diag([8810.0, 8383.0, 4721.0]);

% Controller specifications
p.rw_bw = 0.0299;
p.rw_gm = 10.0;
p.rw_pm = 30.0;

p.bob_bw = 0.15;
p.bob_gm = 18.0;
p.bob_pm = 25.0;

p.tvc_bw = 0.23;
p.tvc_gm = 9.0;
p.tvc_pm = 30.0;

p.rcsdv_bw = 0.07;
p.rcsdv_gm = 15.0;
p.rcsdv_pm = 35.0;

% Structural modes
p.mag_f1 = 0.7;
p.mag_f2 = 4.0;
p.rpws_f1 = 0.13;
p.rpws_f2 = 0.86;
p.slosh_lo = 0.05;
p.slosh_hi = 0.14;

% Numerical tolerances
p.qnorm_tol = 1.0e-9;
p.hmom_tol = 1.0e-3;
p.dv_tol_frac = 0.002;
end
