function M = calculateBinaryMetrics(YTrue,YPred,scores,classNames)
%CALCULATEBINARYMETRICS Figure 3 metrics, all on a 0-100 scale.
classNames = string(classNames(:));
YTrueS = string(YTrue(:));
YPredS = string(YPred(:));
if numel(classNames) ~= 2
    error('calculateBinaryMetrics expects exactly two classes.');
end
[posName,posIdx] = resolvePositiveClass(classNames);
negIdx = setdiff(1:2,posIdx);
negName = classNames(negIdx);

TP = sum(YTrueS==posName & YPredS==posName);
TN = sum(YTrueS==negName & YPredS==negName);
FP = sum(YTrueS==negName & YPredS==posName);
FN = sum(YTrueS==posName & YPredS==negName);

precision = safeDivide(TP,TP+FP);
recall = safeDivide(TP,TP+FN);
f1 = safeDivide(2*precision*recall,precision+recall);
specificity = safeDivide(TN,TN+FP);
accuracy = safeDivide(TP+TN,TP+TN+FP+FN);
balancedAccuracy = (recall+specificity)/2;

n = TP+TN+FP+FN;
po = accuracy;
truePosRate = safeDivide(TP+FN,n);
predPosRate = safeDivide(TP+FP,n);
trueNegRate = safeDivide(TN+FP,n);
predNegRate = safeDivide(TN+FN,n);
pe = truePosRate*predPosRate + trueNegRate*predNegRate;
kappa = safeDivide(po-pe,1-pe);

auc = NaN;
try
    [~,~,~,auc] = perfcurve(cellstr(YTrueS),double(scores(:,posIdx)),char(posName));
catch
end

M.F1 = 100*f1;
M.BalancedAccuracy = 100*balancedAccuracy;
M.Accuracy = 100*accuracy;
M.AUC = 100*auc;
M.Kappa = 100*kappa;
M.Precision = 100*precision;
M.Recall = 100*recall;
M.Specificity = 100*specificity;
end

function y = safeDivide(a,b)
if b==0, y=0; else, y=a/b; end
end
