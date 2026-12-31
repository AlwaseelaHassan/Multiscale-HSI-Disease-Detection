function score = evaluateValidationMacroF1(model,D,cfg)
%EVALUATEVALIDATIONMACROF1 Mean MacroF1 across Leaf, GC and UAS.
values = zeros(1,3);
for s = 1:3
    p = predictScale(model,D.validation.X{s},s,cfg);
    pred = categorical(D.classNames(p.predictedIndex));
    M = calculateBinaryMetrics(D.validation.Y,pred,p.scores,D.classNames);
    values(s) = M.MacroF1/100;
end
score = mean(values);
end
