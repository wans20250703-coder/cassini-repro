function H = str_mode(f, fn, zeta)
% 单位直流增益二阶结构模态。

w = 2.0 * pi * f;
wn = 2.0 * pi * fn;
s = 1i * w;

H = wn^2 ./ (s.^2 + 2.0 * zeta * wn .* s + wn^2);
end
