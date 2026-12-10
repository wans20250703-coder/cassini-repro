function q = q_nrm(q)
% 四元数归一化。

n = sqrt(sum(q .* q));
if n <= eps
    error('q_nrm:zero', 'Zero quaternion cannot be normalized.');
end
q = q / n;
end
