function dq = q_dot(q, w)
% 四元数运动学微分。

wx = w(1);
wy = w(2);
wz = w(3);

Om = [0.0,  wz,  -wy,  wx; ...
     -wz,  0.0,   wx,  wy; ...
      wy, -wx,    0.0, wz; ...
     -wx, -wy,   -wz,  0.0];

dq = 0.5 * Om * q;
end
