function qn = rk4_q(q, w, dt)
% 固定步长四阶龙格库塔四元数传播。

k1 = q_dot(q, w);
k2 = q_dot(q + 0.5 * dt * k1, w);
k3 = q_dot(q + 0.5 * dt * k2, w);
k4 = q_dot(q + dt * k3, w);

qn = q + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
qn = q_nrm(qn);
end
