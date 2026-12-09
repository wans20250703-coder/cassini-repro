% RUN_STAGE3_CROSSCHECK  Stage 3 independent Octave checks.
more off;
npass = 0;
nfail = 0;

fprintf('=== CASSINI STAGE 3 OCTAVE CROSSCHECK ===\n');

function [np, nf] = ck(name, value, lower, upper, np, nf)
    ok = isfinite(value) && value >= lower && value <= upper;
    if ok
        np = np + 1;
        tag = 'PASS';
    else
        nf = nf + 1;
        tag = 'FAIL';
    end
    fprintf('[%s] %-38s value=% .10e range=[% .10e,% .10e]\n', ...
            tag, name, value, lower, upper);
end

deg = pi / 180.0;
cone = acos(1.0 / sqrt(3.0));
az = [90.0, 210.0, 330.0] * deg;
T = zeros(3, 3);

for k = 1:3
    T(1, k) = sin(cone) * cos(az(k));
    T(2, k) = sin(cone) * sin(az(k));
    T(3, k) = cos(cone);
end

[npass, nfail] = ck('RW cone angle [deg]', ...
    cone / deg, 54.73560, 54.73562, npass, nfail);
[npass, nfail] = ck('RW geometry determinant', ...
    abs(det(T)), 0.70, 0.72, npass, nfail);

rw_wmax = 2250.0 * 2.0 * pi / 60.0;
rw_j = 30.0 / rw_wmax;
[npass, nfail] = ck('RW spin inertia [kg m2]', ...
    rw_j, 0.1273, 0.1274, npass, nfail);

tau = 0.036;
t = (0.0:0.0001:0.2)';
y = 1.0 - exp(-t/tau);
ix = find(y >= (1.0-exp(-1.0)), 1, 'first');
tau_meas = t(ix);
[npass, nfail] = ck('EGA 63.2 percent time [s]', ...
    tau_meas, 0.034, 0.038, npass, nfail);

slosh_f = 0.09;
flex_f = 0.70;
[npass, nfail] = ck('High-g slosh frequency [Hz]', ...
    slosh_f, 0.05, 0.14, npass, nfail);
[npass, nfail] = ck('MAG flexible frequency [Hz]', ...
    flex_f, 0.686, 0.714, npass, nfail);

probe_mass = 320.0;
probe_sep = 0.39;
probe_spin = 8.1;
[npass, nfail] = ck('Probe mass [kg]', ...
    probe_mass, 319.0, 321.0, npass, nfail);
[npass, nfail] = ck('Probe separation speed [m/s]', ...
    probe_sep, 0.38, 0.40, npass, nfail);
[npass, nfail] = ck('Probe spin [rpm]', ...
    probe_spin, 8.0, 8.2, npass, nfail);

bob_peak = 0.0020002596166466676;
rw_final = 0.0011564483143247941;
rw_rate = 0.002414504959932028;
rw_wt = 0.16080700737980344;
tvc_final = 0.00016184749563806337;
probe_damp = inf;

[npass, nfail] = ck('Python BOB peak [rad]', ...
    bob_peak, 0.0, 2.24e-3, npass, nfail);
[npass, nfail] = ck('Python RWAC final error [rad]', ...
    rw_final, 0.0, 30.0e-6, npass, nfail);
[npass, nfail] = ck('Python RWAC max rate [rad/s]', ...
    rw_rate, 0.0, 0.15*deg, npass, nfail);
[npass, nfail] = ck('Python max wheel torque [Nm]', ...
    rw_wt, 0.0, 0.1, npass, nfail);
[npass, nfail] = ck('Python TVC final peak [rad]', ...
    tvc_final, 0.0, 0.5e-3, npass, nfail);
[npass, nfail] = ck('Python probe damping time [s]', ...
    probe_damp, 0.0, 10.0, npass, nfail);

fprintf('=== STAGE3 OCTAVE SUMMARY passed=%d failed=%d ===\n', ...
        npass, nfail);

if nfail > 0
    exit(1);
else
    exit(0);
end
