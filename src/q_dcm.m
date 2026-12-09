function C = q_dcm(q)
% Q_DCM  Inertial-to-body direction cosine matrix.

q = q_nrm(q);
x = q(1);
y = q(2);
z = q(3);
s = q(4);

C = [x*x-y*y-z*z+s*s, 2.0*(x*y+z*s),   2.0*(x*z-y*s); ...
     2.0*(x*y-z*s),   -x*x+y*y-z*z+s*s, 2.0*(y*z+x*s); ...
     2.0*(x*z+y*s),    2.0*(y*z-x*s),  -x*x-y*y+z*z+s*s];
end
