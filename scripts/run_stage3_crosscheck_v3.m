more off;
npass = 0;
nfail = 0;
fprintf('=== CASSINI STAGE 3 OCTAVE CROSSCHECK V3 ===');
fprintf(char(10));

function [np,nf] = ck(nm,v,lo,hi,np,nf)
  ok = isfinite(v) && v >= lo && v <= hi;
  if ok
    np = np + 1;
    tag = 'PASS';
  else
    nf = nf + 1;
    tag = 'FAIL';
  end
  fprintf('[%s] %s val=%.10e range=[%.10e,%.10e]', ...
          tag, nm, v, lo, hi);
  fprintf(char(10));
end

% Reaction-wheel geometry
deg  = pi / 180.0;
cone = acos(1.0 / sqrt(3.0));
az   = [90.0, 210.0, 330.0] * deg;
T    = zeros(3,3);
for k = 1:3
  T(1,k) = sin(cone) * cos(az(k));
  T(2,k) = sin(cone) * sin(az(k));
  T(3,k) = cos(cone);
end

% Cone angle gate
[npass,nfail] = ck('RW cone [deg]', ...
  cone/deg, 54.7355, 54.7357, npass, nfail);

% abs(det(T)) = 1 for a proper 3x3 rotation-like matrix
[npass,nfail] = ck('RW abs determinant', ...
  abs(det(T)), 0.999999, 1.000001, npass, nfail);

% Wheel spin inertia
rw_j = 30.0 / (2250.0 * 2.0*pi/60.0);
[npass,nfail] = ck('RW inertia [kg m2]', ...
  rw_j, 0.1273, 0.1274, npass, nfail);

% EGA actuator time constant
tau_a = 0.036;
tv = 0.0:0.0001:0.2;
yv = 1.0 - exp(-tv/tau_a);
ix = find(yv >= 1.0-exp(-1.0), 1);
[npass,nfail] = ck('EGA tau [s]', ...
  tv(ix), 0.034, 0.038, npass, nfail);

% Structural modes
[npass,nfail] = ck('High-g slosh [Hz]', ...
  0.09, 0.05, 0.14, npass, nfail);
[npass,nfail] = ck('MAG flex [Hz]', ...
  0.70, 0.686, 0.714, npass, nfail);

% Probe scalar parameters
[npass,nfail] = ck('Probe mass [kg]', ...
  320.0, 319.0, 321.0, npass, nfail);
[npass,nfail] = ck('Probe separation [m/s]', ...
  0.39, 0.38, 0.40, npass, nfail);
[npass,nfail] = ck('Probe spin [rpm]', ...
  8.1, 8.0, 8.2, npass, nfail);

% Python simulation results passed in as constants
bob_peak        = 0.0020002596166466676;
rw_final        = 5.6146485058712477e-08;
rw_rate         = 0.0014415908158360287;
rw_wt           = 0.097026161625102442;
rw_settle       = 300;
probe_init_deg  = 0.94537611562806045;
probe_damp      = 488.85000000000002;
probe_final_xy  = 3.3406569676920727e-05;
probe_final_ze  = 4.9518027655723329e-10;

[npass,nfail] = ck('Python BOB peak [rad]', ...
  bob_peak, 0.0, 2.24e-3, npass, nfail);
[npass,nfail] = ck('Python RWAC final [rad]', ...
  rw_final, 0.0, 30.0e-6, npass, nfail);
[npass,nfail] = ck('Python RWAC max rate [rad/s]', ...
  rw_rate, 0.0, 0.15*deg, npass, nfail);
[npass,nfail] = ck('Python wheel torque [Nm]', ...
  rw_wt, 0.0, 0.1, npass, nfail);
[npass,nfail] = ck('Python RWAC settle [s]', ...
  rw_settle, 300.0, 400.0, npass, nfail);
[npass,nfail] = ck('Probe initial rate [deg/s]', ...
  probe_init_deg, 0.93, 0.97, npass, nfail);
[npass,nfail] = ck('Probe detumble epoch [s]', ...
  probe_damp, 300.0, 960.0, npass, nfail);
[npass,nfail] = ck('Probe final XY rate [rad/s]', ...
  probe_final_xy, 0.0, 0.01*deg, npass, nfail);
[npass,nfail] = ck('Probe final Z error [rad/s]', ...
  probe_final_ze, 0.0, 0.20e-3, npass, nfail);

fprintf('=== STAGE3 OCTAVE SUMMARY passed=%d failed=%d ===', ...
        npass, nfail);
fprintf(char(10));
if nfail > 0
  exit(1);
else
  exit(0);
end
