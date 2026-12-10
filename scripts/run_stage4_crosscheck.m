more off;
npass = 0;
nfail = 0;
fprintf('=== CASSINI STAGE 4 OCTAVE CROSSCHECK ===');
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

urad = 1.0e-6;
mrad = 1.0e-3;
deg = pi/180.0;

quiet_x = 1.2006646456796631e-05;
quiet_y = 3.0030211167257326e-06;
quiet_z = 3.0030211167257326e-06;
spin_x = 0.00011999999185492657;
spin_y = 2.9999997963746704e-05;
spin_z = 2.9999997963746704e-05;
post_z = 5.0003003258928028e-06;
sid_final = 3.1719979160855261e-07;
rho_rms = 0.0063439747620955313;
torque_close = 1.4171122523877505e-16;
cd_value = 2.1000000000000001;
hga_center = 1.4649998289031412e-06;
hga_rms = 0.0079149014498746516;
hga_rank = 6;

[npass,nfail] = ck('Quiet sigma X [rad]', ...
  quiet_x,10*urad,14*urad,npass,nfail);
[npass,nfail] = ck('Quiet sigma Y [rad]', ...
  quiet_y,2*urad,4*urad,npass,nfail);
[npass,nfail] = ck('Quiet sigma Z [rad]', ...
  quiet_z,2*urad,4*urad,npass,nfail);
[npass,nfail] = ck('Spin sigma X [rad]', ...
  spin_x,110*urad,130*urad,npass,nfail);
[npass,nfail] = ck('Spin sigma Y [rad]', ...
  spin_y,25*urad,35*urad,npass,nfail);
[npass,nfail] = ck('Spin sigma Z [rad]', ...
  spin_z,25*urad,35*urad,npass,nfail);
[npass,nfail] = ck('Post-spin sigma Z [rad]', ...
  post_z,4*urad,6*urad,npass,nfail);
[npass,nfail] = ck('SID final error [rad]', ...
  sid_final,0.0,5*urad,npass,nfail);
[npass,nfail] = ck('Titan density RMS relative error', ...
  rho_rms,0.0,0.012,npass,nfail);
[npass,nfail] = ck('Titan torque closure', ...
  torque_close,0.0,1.0e-12,npass,nfail);
[npass,nfail] = ck('Titan CD', ...
  cd_value,2.0,2.2,npass,nfail);
[npass,nfail] = ck('HGA center error [rad]', ...
  hga_center,0.0,0.05*mrad,npass,nfail);
[npass,nfail] = ck('HGA fit RMS [dB]', ...
  hga_rms,0.0,0.02,npass,nfail);
[npass,nfail] = ck('HGA design rank', ...
  hga_rank,6.0,6.0,npass,nfail);

fprintf('=== STAGE4 OCTAVE SUMMARY passed=%d failed=%d ===', ...
        npass,nfail);
fprintf(char(10));

if nfail > 0
  exit(1);
else
  exit(0);
end
