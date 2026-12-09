function plot_stage2()
% PLOT_STAGE2  Generate intermediate SOI, loop and modal diagnostics.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'src'));

figdir = fullfile(root, 'figures');
datdir = fullfile(root, 'data');

if ~exist(figdir, 'dir')
    mkdir(figdir);
end
if ~exist(datdir, 'dir')
    mkdir(datdir);
end

p = cas_prm();

% SOI curve
s = soi_run(1.0);
csvwrite(fullfile(datdir, 'stage2_soi.csv'), [s.t, s.m, s.dv]);

f1 = figure('visible', 'off');

subplot(2,1,1);
plot(s.t/60.0, s.dv, 'b-', 'linewidth', 1.5);
hold on;
plot([0.0, p.t_soi/60.0], [p.dv_soi, p.dv_soi], 'r--');
grid on;
xlabel('Time [min]');
ylabel('Delta-V [m/s]');
title('SOI variable-mass reconstruction');
legend('Reconstruction', 'Paper value', 'location', 'southeast');

subplot(2,1,2);
plot(s.t/60.0, s.m, 'k-', 'linewidth', 1.5);
grid on;
xlabel('Time [min]');
ylabel('Mass [kg]');
title('SOI mass depletion');

print(f1, fullfile(figdir, 'stage2_soi.png'), '-dpng', '-r200');
close(f1);

% Low-order loop baselines
r1 = lp_rsp(p.rw_bw);
r2 = lp_rsp(p.bob_bw);
r3 = lp_rsp(p.tvc_bw);
r4 = lp_rsp(p.rcsdv_bw);

csvwrite(fullfile(datdir, 'stage2_rwac_bode.csv'), ...
         [r1.f, r1.mag_db, r1.ph_deg]);
csvwrite(fullfile(datdir, 'stage2_bob_bode.csv'), ...
         [r2.f, r2.mag_db, r2.ph_deg]);
csvwrite(fullfile(datdir, 'stage2_tvc_bode.csv'), ...
         [r3.f, r3.mag_db, r3.ph_deg]);
csvwrite(fullfile(datdir, 'stage2_rcsdv_bode.csv'), ...
         [r4.f, r4.mag_db, r4.ph_deg]);

f2 = figure('visible', 'off');

subplot(2,1,1);
semilogx(r1.f, r1.mag_db, 'b-', ...
         r2.f, r2.mag_db, 'r-', ...
         r3.f, r3.mag_db, 'k-', ...
         r4.f, r4.mag_db, 'g-');
hold on;
plot([min(r1.f), max(r3.f)], [0.0, 0.0], 'm--');
grid on;
xlabel('Frequency [Hz]');
ylabel('Magnitude [dB]');
title('Low-order analytical loop baselines');
legend('RWAC', 'BOB', 'TVC', 'RCS-dV', '0 dB');

subplot(2,1,2);
semilogx(r1.f, r1.ph_deg, 'b-', ...
         r2.f, r2.ph_deg, 'r-', ...
         r3.f, r3.ph_deg, 'k-', ...
         r4.f, r4.ph_deg, 'g-');
grid on;
xlabel('Frequency [Hz]');
ylabel('Phase [deg]');

print(f2, fullfile(figdir, 'stage2_loop_baselines.png'), '-dpng', '-r200');
close(f2);

% Structural modes
f = logspace(-3.0, 1.2, 5000)';
Hm = abs(str_mode(f, p.mag_f1, 0.005));
Hr = abs(str_mode(f, p.rpws_f1, 0.002));
Hs = abs(str_mode(f, 0.09, 0.10));

csvwrite(fullfile(datdir, 'stage2_modes.csv'), [f, Hm, Hr, Hs]);

f3 = figure('visible', 'off');
semilogx(f, 20.0*log10(Hm), 'b-', ...
         f, 20.0*log10(Hr), 'r-', ...
         f, 20.0*log10(Hs), 'k-', 'linewidth', 1.2);
grid on;
xlabel('Frequency [Hz]');
ylabel('Magnitude [dB]');
title('Cassini structural and high-g slosh mode locations');
legend('MAG boom 0.7 Hz', 'RPWS 0.13 Hz', 'Slosh 0.09 Hz');

print(f3, fullfile(figdir, 'stage2_modes.png'), '-dpng', '-r200');
close(f3);

fprintf('PLOT_STAGE2_OK files=3\n');
end
