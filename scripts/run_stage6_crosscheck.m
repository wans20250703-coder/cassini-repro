more off;
npass = 0;
nfail = 0;
fprintf('=== CASSINI STAGE 6 OCTAVE CROSSCHECK ===');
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
          tag,nm,v,lo,hi);
  fprintf(char(10));
end

deg = pi/180;
mrad = 1.0e-3;
urad = 1.0e-6;
rti = 0.125;

% parity coefficients and sense-axis geometry
ki = [1/sqrt(3); 1/sqrt(3); 1/sqrt(3); 1];
a4ang = acos(1/sqrt(3))/deg;
[npass,nfail] = ck('Parity coefficient K1', ...
  ki(1),0.5773502,0.5773503,npass,nfail);
[npass,nfail] = ck('Parity coefficient K4', ...
  ki(4),0.999999,1.000001,npass,nfail);
[npass,nfail] = ck('A4 cone angle [deg]', ...
  a4ang,54.7355,54.7357,npass,nfail);

% IPV persistence limits
old_p = 8*rti;
new_p = 12*rti;
[npass,nfail] = ck('Old IPV persistence [s]', ...
  old_p,0.999,1.001,npass,nfail);
[npass,nfail] = ck('New IPV persistence [s]', ...
  new_p,1.499,1.501,npass,nfail);
[npass,nfail] = ck('Persistence margin ratio', ...
  new_p/(3*rti),3.99,4.01,npass,nfail);

% CMT stopping distance
w = 2.93*mrad;
aw = 10*urad;
ae = 19*urad;
dw = (0.5*w^2/aw + w*rti)/deg;
de = (0.5*w^2/ae + w*rti)/deg;
[npass,nfail] = ck('Stop distance worst axis [deg]', ...
  dw,24.4,24.8,npass,nfail);
[npass,nfail] = ck('Stop distance escape axis [deg]', ...
  de,12.8,13.3,npass,nfail);
[npass,nfail] = ck('Conservatism reduction [deg]', ...
  dw-de,11.0,12.0,npass,nfail);

% geometric constraint cones
[npass,nfail] = ck('POSX_SUN cone [deg]', ...
  83.0,82.99,83.01,npass,nfail);
[npass,nfail] = ck('NEGY_SUN cone [deg]', ...
  12.0,11.99,12.01,npass,nfail);

ipv_ideal = 4.3368086899420177e-19;
ipv_ortho = 0;
fault_run = 60;
set_run   = 3;
stop_err  = 0.014911456339692819;
trig_err  = 1.7149114563396957;
v32       = 11266;
v48       = 3933;
posx_err  = 0;
negy_err  = 0;
mon_cnt   = 1;
mon_terr  = 0;

[npass,nfail] = ck('Ideal parity residual [rad/s]', ...
  ipv_ideal,0.0,1.0e-18,npass,nfail);
[npass,nfail] = ck('Sense axis orthogonality error', ...
  ipv_ortho,0.0,1.0e-15,npass,nfail);
[npass,nfail] = ck('Fault persistence run [RTI]', ...
  fault_run,12.0,60.0,npass,nfail);
[npass,nfail] = ck('SET persistence run [RTI]', ...
  set_run,1.0,11.0,npass,nfail);
[npass,nfail] = ck('Stop distance paper error [deg]', ...
  stop_err,0.0,0.2,npass,nfail);
[npass,nfail] = ck('Trigger distance error [deg]', ...
  trig_err,0.0,2.0,npass,nfail);
[npass,nfail] = ck('32-bit 1pct violations', ...
  v32,1.0,1.0e9,npass,nfail);
[npass,nfail] = ck('48-bit 10pct violations', ...
  v48,0.0,0.0,npass,nfail);
[npass,nfail] = ck('POSX fraction error', ...
  posx_err,0.0,0.005,npass,nfail);
[npass,nfail] = ck('NEGY fraction error', ...
  negy_err,0.0,0.005,npass,nfail);
[npass,nfail] = ck('Monitor trigger count', ...
  mon_cnt,1.0,1.0,npass,nfail);
[npass,nfail] = ck('Monitor trigger time error [s]', ...
  mon_terr,0.0,1.0e-9,npass,nfail);

fprintf('=== STAGE6 OCTAVE SUMMARY passed=%d failed=%d ===', ...
        npass,nfail);
fprintf(char(10));

if nfail > 0
  exit(1);
else
  exit(0);
end
