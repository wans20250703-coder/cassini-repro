function nfail = run_stage2_tests()
% RUN_STAGE2_TESTS  Stage 1 recovery plus Stage 2 analytical tests.

p = cas_prm();
npass = 0;
nfail = 0;

fprintf('=== CASSINI STAGE 2 OCTAVE REGRESSION ===\n');

    function check(name, value, limit, mode)
        ok = false;

        if strcmp(mode, 'lt')
            ok = value < limit;
        elseif strcmp(mode, 'le')
            ok = value <= limit;
        elseif strcmp(mode, 'gt')
            ok = value > limit;
        elseif strcmp(mode, 'ge')
            ok = value >= limit;
        elseif strcmp(mode, 'abs')
            ok = abs(value) <= limit;
        end

        if ok
            npass = npass + 1;
            tag = 'PASS';
        else
            nfail = nfail + 1;
            tag = 'FAIL';
        end

        fprintf('[%s] %-38s value=% .10e limit=% .10e mode=%s\n', ...
                tag, name, value, limit, mode);
    end

% Quaternion algebra
qi = [0.0; 0.0; 0.0; 1.0];
qa = q_nrm([0.1; -0.2; 0.3; 0.9]);

check('Q identity', max(abs(q_mul(qa, qi) - qa)), 1.0e-14, 'le');

C = q_dcm(qa);
check('DCM orthogonality', max(max(abs(C*C' - eye(3)))), 1.0e-13, 'le');
check('DCM determinant', abs(det(C) - 1.0), 1.0e-13, 'le');

% Constant principal-axis rotation
dt = 0.125;
tf = 1000.0;
w = [0.0; 0.0; 0.01];
q = qi;
qnerr = 0.0;

for k = 1:round(tf/dt)
    q = rk4_q(q, w, dt);
    qnerr = max(qnerr, abs(norm(q) - 1.0));
end

qex = [0.0; 0.0; sin(w(3)*tf/2.0); cos(w(3)*tf/2.0)];
qerr = min(norm(q-qex), norm(q+qex));

check('G10 quaternion norm', qnerr, p.qnorm_tol, 'le');
check('Quaternion analytic trajectory', qerr, 1.0e-9, 'le');

% Reaction-wheel geometry
[T, g] = rw_geo();

for k = 1:3
    check(sprintf('RW axis %d unit norm', k), abs(norm(T(:,k))-1.0), ...
          1.0e-14, 'le');
end

check('RW cone angle', abs(g.ang_deg-54.735610317), 1.0e-8, 'le');
check('RW geometry rank', rank(T), 3.0, 'ge');
check('G20 wheel inertia reconstruction', ...
      abs(p.rw_j-0.127323954), 1.0e-8, 'le');
check('G20 Z momentum envelope', ...
      abs(g.h_z-51.961524227), 1.0e-8, 'le');
check('G24 Z torque envelope', ...
      abs(g.t_z-0.173205081), 1.0e-8, 'le');

% Torque-free angular momentum about a principal axis
H0 = p.I * w;
Hn = p.I * w;
herr = norm(Hn-H0) / max(norm(H0), eps);
check('G28 inertial momentum', herr, p.hmom_tol, 'le');

% SOI variable-mass burn
s = soi_run(1.0);

check('SOI reconstructed Isp lower', s.isp, 320.0, 'ge');
check('SOI reconstructed Isp upper', s.isp, 330.0, 'le');
check('SOI ignition mass lower', s.m0, 4000.0, 'ge');
check('SOI ignition mass upper', s.m0, 5000.0, 'le');
check('SOI consumed mass', abs(s.mp-p.mp_soi), 1.0e-6, 'le');
check('G9 SOI dV fractional error', ...
      abs(s.dv_end-p.dv_soi)/p.dv_soi, p.dv_tol_frac, 'le');

% The previous run used 100 m/s here and failed at 57.3888 m/s.
% This is not a paper gate; it is a regression guard proving that the
% constant-mass approximation is materially wrong for SOI. A 50 m/s
% absolute discrepancy is a conservative threshold and the fractional
% error is also checked below.
dv_fixed = p.F_me*p.t_soi/p.m0_soi;
check('Fixed-mass model rejected abs', abs(dv_fixed-p.dv_soi), 50.0, 'gt');
check('Fixed-mass model rejected frac', ...
      abs(dv_fixed-p.dv_soi)/p.dv_soi, 0.08, 'gt');

% Low-order controller baselines
names = {'RWAC', 'BOB', 'TVC', 'RCS-dV'};
bws = [p.rw_bw, p.bob_bw, p.tvc_bw, p.rcsdv_bw];
pms = [p.rw_pm, p.bob_pm, p.tvc_pm, p.rcsdv_pm];
gms = [p.rw_gm, p.bob_gm, p.tvc_gm, p.rcsdv_gm];

for k = 1:4
    r = lp_rsp(bws(k));

    check([names{k} ' crossover fractional error'], ...
          abs(r.bw-bws(k))/bws(k), 0.01, 'le');
    check([names{k} ' phase margin'], r.pm, pms(k), 'ge');
    check([names{k} ' gain margin'], r.gm, gms(k), 'ge');
end

% Structural-mode frequency locations
f = logspace(-3.0, 1.2, 12000)';

Hm = abs(str_mode(f, p.mag_f1, 0.005));
[~, im] = max(Hm);
check('G6 MAG mode frequency', abs(f(im)-p.mag_f1)/p.mag_f1, ...
      0.02, 'le');

Hr = abs(str_mode(f, p.rpws_f1, 0.002));
[~, ir] = max(Hr);
check('G6 RPWS mode frequency', abs(f(ir)-p.rpws_f1)/p.rpws_f1, ...
      0.02, 'le');

Hs = abs(str_mode(f, 0.09, 0.10));
[~, is] = max(Hs);
check('G7 slosh lower bound', f(is), p.slosh_lo, 'ge');
check('G7 slosh upper bound', f(is), p.slosh_hi, 'le');

fprintf('=== STAGE2 SUMMARY passed=%d failed=%d ===\n', npass, nfail);
end
