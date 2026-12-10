more off;
npass = 0;
nfail = 0;
fprintf('=== CASSINI STAGE 5 OCTAVE CROSSCHECK ===');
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

micro = 1.0e-6;
rpm2rads = 2*pi/60;
day = 86400;

T = [0,-1/sqrt(2),1/sqrt(2); ...
     2/sqrt(6),-1/sqrt(6),-1/sqrt(6); ...
     1/sqrt(3),1/sqrt(3),1/sqrt(3)];
dw = [159;-63;628];
tau = -T*(dw*rpm2rads)*0.16/(40*day);

[npass,nfail] = ck('RW transform determinant', ...
  abs(det(T)),0.999999,1.000001,npass,nfail);
[npass,nfail] = ck('GWE torque X [Nm]', ...
  tau(1),2.30*micro,2.45*micro,npass,nfail);
[npass,nfail] = ck('GWE torque Y [Nm]', ...
  tau(2),-0.56*micro,-0.42*micro,npass,nfail);
[npass,nfail] = ck('GWE torque Z [Nm]', ...
  tau(3),1.95*micro,2.12*micro,npass,nfail);

tx1 = 158.4 - 1.71;
tx9055 = 158.4/(9.055^2) - 1.71;
[npass,nfail] = ck('Total X torque at 1 AU [uNm]', ...
  tx1,156.68,156.70,npass,nfail);
[npass,nfail] = ck('Total X torque at 9.055 AU [uNm]', ...
  tx9055,0.20,0.24,npass,nfail);

gwe_err = 6.3142962567322776e-06;
table_close = 2.2204460492503131e-16;
solar_diff = 7.7460687245195015;
equip_frac = 0.23666666666666666;
thr_frac = 0.22815750915750915;
set_count = 15;
set_detect = 15;
set_recovery = 1.0000000001978151;
thermal_frac = 1;
thermal_margin = 2.3999999999999986;
rpws = 0.14371882349109616;

[npass,nfail] = ck('GWE vector error [Nm]', ...
  gwe_err,0.0,0.10*micro,npass,nfail);
[npass,nfail] = ck('Table 17 closure [uNm]', ...
  table_close,0.0,1.0e-12,npass,nfail);
[npass,nfail] = ck('Solar fit difference [percent]', ...
  solar_diff,7.0,8.5,npass,nfail);
[npass,nfail] = ck('Equipment max cycle fraction', ...
  equip_frac,0.0,0.30,npass,nfail);
[npass,nfail] = ck('Thruster max cycle fraction', ...
  thr_frac,0.20,0.25,npass,nfail);
[npass,nfail] = ck('Injected SET count', ...
  set_count,14.0,20.0,npass,nfail);
[npass,nfail] = ck('Detected SET count', ...
  set_detect,14.0,20.0,npass,nfail);
[npass,nfail] = ck('SET recovery [s]', ...
  set_recovery,0.0,2.0,npass,nfail);
[npass,nfail] = ck('Thermal in-range fraction', ...
  thermal_frac,1.0,1.0,npass,nfail);
[npass,nfail] = ck('Minimum thermal margin [C]', ...
  thermal_margin,2.0,20.0,npass,nfail);
[npass,nfail] = ck('RPWS correction factor', ...
  rpws,0.143,0.145,npass,nfail);

fprintf('=== STAGE5 OCTAVE SUMMARY passed=%d failed=%d ===', ...
        npass,nfail);
fprintf(char(10));

if nfail > 0
  exit(1);
else
  exit(0);
end
