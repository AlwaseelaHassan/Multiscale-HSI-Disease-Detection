function padj = holmCorrection(p)
%HOLMCORRECTION Holm step-down adjusted p-values.
p = p(:);
padj = NaN(size(p));
valid = isfinite(p);
pv = p(valid);
if isempty(pv), return; end
[ps,ord] = sort(pv);
m = numel(ps);
adj = zeros(m,1);
for i = 1:m
    adj(i) = min(1,(m-i+1)*ps(i));
end
for i = 2:m
    adj(i) = max(adj(i),adj(i-1));
end
tmp = zeros(m,1); tmp(ord)=adj;
padj(valid)=tmp;
end
