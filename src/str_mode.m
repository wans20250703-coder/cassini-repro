function H = str_mode(f, fn, zeta)
% STR_MODE  Unit-DC-gain second-order structural mode response.

w = 2.0 * pi * f;
wn = 2.0 * pi * fn;
s = 1i * w;

H = wn^2 ./ (s.^2 + 2.0 * zeta * wn .* s + wn^2);
end
