function dq = q_dot(q, w)
% Q_DOT  Scalar-last quaternion kinematics.

wx = w(1);
wy = w(2);
wz = w(3);

Om = [0.0,  wz,  -wy,  wx; ...
     -wz,  0.0,   wx,  wy; ...
      wy, -wx,    0.0, wz; ...
     -wx, -wy,   -wz,  0.0];

dq = 0.5 * Om * q;
end
