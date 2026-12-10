function q = q_nrm(q)
% 四元数归一化。

n = sqrt(sum(q .* q));
if n <= eps
    error('错误：q_nrm:zero', '错误：Zero quaternion cannot be normalized.');
end
q = q / n;
end
