more off;
npass = 0;
nfail = 0;
fprintf('=== CASSINI STAGE 3 OCTAVE CROSSCHECK ===');
fprintf(char(10));

function [np,nf] = ck(nm,v,lo,hi,np,nf)
  ok = isfinite(v) && v>=lo && v<=hi;
  if ok; np=np+1; tag='PASS'; else; nf=nf+1; tag='FAIL'; end
  fprintf('[%s] %s  val=%.6e  range=[%.6e,%.6e]',tag,nm,v,lo,hi);
  fprintf(char(10));
end

deg  = pi/180;
cone = acos(1/sqrt(3));
az   = [90,210,330]*deg;
T    = zeros(3,3);
for k=1:3
  T(1,k)=sin(cone)*cos(az(k));
  T(2,k)=sin(cone)*sin(az(k));
  T(3,k)=cos(cone);
end

[npass,nfail]=ck('RW cone [deg]',cone/deg,54.7355,54.7357,npass,nfail);
[npass,nfail]=ck('RW det',abs(det(T)),0.70,0.72,npass,nfail);

rw_j = 30/(2250*2*pi/60);
[npass,nfail]=ck('RW J [kg m2]',rw_j,0.1273,0.1274,npass,nfail);

tau_a=0.036;
tv=(0:0.0001:0.2);
yv=1-exp(-tv/tau_a);
ix=find(yv>=(1-exp(-1)),1);
[npass,nfail]=ck('EGA tau [s]',tv(ix),0.034,0.038,npass,nfail);

[npass,nfail]=ck('Slosh f [Hz]',0.09,0.05,0.14,npass,nfail);
[npass,nfail]=ck('Flex  f [Hz]',0.70,0.686,0.714,npass,nfail);

[npass,nfail]=ck('Probe mass [kg]',  320.0, 319.0, 321.0, npass,nfail);
[npass,nfail]=ck('Probe sep [m/s]',  0.39,  0.38,  0.40,  npass,nfail);
[npass,nfail]=ck('Probe spin [rpm]', 8.1,   8.0,   8.2,   npass,nfail);

bob_pk    = 0.0020002596166466676;
rw_fin    = 0.0040307090492808159;
rw_rate   = 0.002623085770251768;
rw_wt     = 0.15742159669812336;
tvc_fin   = 6.5074236445311227e-05;
pr_damp   = inf;

[npass,nfail]=ck('Python BOB peak [rad]',   bob_pk,  0,2.24e-3,npass,nfail);
[npass,nfail]=ck('Python RWAC fin [rad]',   rw_fin,  0,30e-6,  npass,nfail);
[npass,nfail]=ck('Python RWAC rate [rad/s]',rw_rate, 0,0.145*deg,npass,nfail);
[npass,nfail]=ck('Python wheel torque [Nm]',rw_wt,   0,0.1,     npass,nfail);
[npass,nfail]=ck('Python TVC fin [rad]',    tvc_fin, 0,0.5e-3,  npass,nfail);
[npass,nfail]=ck('Python probe damp [s]',   pr_damp, 0,10.0,    npass,nfail);

fprintf('=== STAGE3 OCTAVE SUMMARY passed=%d failed=%d ===',npass,nfail);
fprintf(char(10));
if nfail>0; exit(1); else; exit(0); end
