function M = calculateBinaryMetrics(YTrue,YPred,scores,classNames)
%CALCULATEBINARYMETRICS Binary metrics without confusionmat type pitfalls.
classNames = string(classNames(:));
YTrueS = string(YTrue(:));
YPredS = string(YPred(:));
if numel(classNames) ~= 2
    error('calculateBinaryMetrics expects two classes.');
end
[posName,posIdx] = resolvePositiveClass(classNames);
negIdx = setdiff(1:2,posIdx);
negName = classNames(negIdx);

TP = sum(YTrueS==posName & YPredS==posName);
TN = sum(YTrueS==negName & YPredS==negName);
FP = sum(YTrueS==negName & YPredS==posName);
FN = sum(YTrueS==posName & YPredS==negName);

precisionPos = safeDivide(TP,TP+FP);
recallPos = safeDivide(TP,TP+FN);
f1Pos = safeDivide(2*precisionPos*recallPos,precisionPos+recallPos);
precisionNeg = safeDivide(TN,TN+FN);
recallNeg = safeDivide(TN,TN+FP);
f1Neg = safeDivide(2*precisionNeg*recallNeg,precisionNeg+recallNeg);

accuracy = safeDivide(TP+TN,TP+TN+FP+FN);
balancedAccuracy = (recallPos+recallNeg)/2;
macroF1 = (f1Pos+f1Neg)/2;
specificity = recallNeg;

auc = NaN;
try
    [~,~,~,auc] = perfcurve(cellstr(YTrueS),double(scores(:,posIdx)),char(posName));
catch
end

M.Accuracy = 100*accuracy;
M.MacroF1 = 100*macroF1;
M.BalancedAccuracy = 100*balancedAccuracy;
M.Precision = 100*precisionPos;
M.Recall = 100*recallPos;
M.Sensitivity = 100*recallPos;
M.Specificity = 100*specificity;
M.AUC = 100*auc;
M.TP = TP; M.TN = TN; M.FP = FP; M.FN = FN;
end

function y = safeDivide(a,b)
if b==0, y = 0; else, y = a/b; end
end
