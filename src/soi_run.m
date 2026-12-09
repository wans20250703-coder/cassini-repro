function o = soi_run(dt)
% SOI_RUN  Variable-mass reconstruction of the 96-minute SOI burn.

if nargin < 1
    dt = 1.0;
end

p = cas_prm();
n = round(p.t_soi / dt) + 1;

t = zeros(n, 1);
m = zeros(n, 1);
dv = zeros(n, 1);

m(1) = p.m0_soi;

for k = 2:n
    t(k) = (k - 1) * dt;
    m_old = m(k-1);
    m_new = m_old - p.mdot_me * dt;

    if m_new <= 0.0
        error('soi_run:mass', 'SOI mass became non-positive.');
    end

    dv(k) = dv(k-1) + p.ve_me * log(m_old / m_new);
    m(k) = m_new;
end

o = struct();
o.t = t;
o.m = m;
o.dv = dv;
o.mp = m(1) - m(end);
o.dv_end = dv(end);
o.isp = p.isp_me;
o.m0 = p.m0_soi;
end
