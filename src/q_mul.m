function q = q_mul(a, b)
% Q_MUL  Hamilton product for scalar-last quaternions.

av = a(1:3);
bv = b(1:3);
as = a(4);
bs = b(4);

q = [as * bv + bs * av + cross(av, bv); ...
     as * bs - dot(av, bv)];
end
