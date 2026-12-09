function [T, g] = rw_geo()
% RW_GEO  Three-wheel Cassini geometry.

p = cas_prm();
az = [90.0, 210.0, 330.0] * pi / 180.0;

T = zeros(3, 3);
for k = 1:3
    T(1, k) = sin(p.rw_ang) * cos(az(k));
    T(2, k) = sin(p.rw_ang) * sin(az(k));
    T(3, k) = cos(p.rw_ang);
end

g = struct();
g.ang_deg = p.rw_ang * 180.0 / pi;
g.h_z = 3.0 * p.rw_hmax * cos(p.rw_ang);
g.h_xy = 2.0 * p.rw_hmax * sin(p.rw_ang);
g.t_z = 3.0 * p.rw_tmax * cos(p.rw_ang);
g.t_xy = 2.0 * p.rw_tmax * sin(p.rw_ang);
end
