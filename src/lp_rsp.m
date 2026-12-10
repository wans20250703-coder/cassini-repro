function o = lp_rsp(bw_hz)
% 无工具箱一阶环路响应。

f = logspace(log10(bw_hz) - 2.0, log10(bw_hz) + 2.0, 2001)';
w = 2.0 * pi * f;
wc = 2.0 * pi * bw_hz;
s = 1i * w;

L = wc ./ s;
mag = abs(L);
ph = angle(L) * 180.0 / pi;

[~, ix] = min(abs(20.0 * log10(mag)));
bw_meas = f(ix);
pm_meas = 180.0 + ph(ix);

o = struct();
o.f = f;
o.L = L;
o.mag_db = 20.0 * log10(mag);
o.ph_deg = ph;
o.bw = bw_meas;
o.pm = pm_meas;
o.gm = Inf;
end
