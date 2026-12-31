function L = differenceLoss(shared,private)
%DIFFERENCELOSS Squared normalized cross-correlation between shared/private.
S = stripdims(shared);
P = stripdims(private);
S = S - mean(S,2);
P = P - mean(P,2);
S = S ./ (sqrt(sum(S.^2,1)+1e-8));
P = P ./ (sqrt(sum(P.^2,1)+1e-8));
n = size(S,2);
C = (S*P')/max(n,1);
L = mean(C.^2,'all');
end
