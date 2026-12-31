function L = coralLoss(X,Y)
%CORALLOSS CORAL covariance alignment loss between two embedding batches.
X = stripdims(X);
Y = stripdims(Y);
if size(X,2) ~= size(Y,2)
    error('CORAL inputs must contain the same matched batch size.');
end
X = X - mean(X,2);
Y = Y - mean(Y,2);
n = size(X,2);
Cx = (X*X')/max(n-1,1);
Cy = (Y*Y')/max(n-1,1);
d = size(X,1);
L = sum((Cx-Cy).^2,'all')/(4*d*d);
end
