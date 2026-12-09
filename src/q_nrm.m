function q = q_nrm(q)
% Q_NRM  Normalize a scalar-last quaternion.

n = sqrt(sum(q .* q));
if n <= eps
    error('q_nrm:zero', 'Zero quaternion cannot be normalized.');
end
q = q / n;
end
