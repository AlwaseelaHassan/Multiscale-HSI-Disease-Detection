function out = evaluateModel(model,D,cfg,runIndex)
%EVALUATEMODEL Evaluate each architecture separately on Leaf, GC and UAS.
metricRows = table();
predRows = table();
out.attention = cell(1,3);
out.embeddings = cell(1,3);
out.confusion = cell(1,3);

for s = 1:3
    p = predictScale(model,D.test.X{s},s,cfg);
    YPred = categorical(D.classNames(p.predictedIndex));
    M = calculateBinaryMetrics(D.test.Y,YPred,p.scores,D.classNames);

    row = table(string(D.scales(s)),M.Accuracy,M.MacroF1,M.BalancedAccuracy, ...
        M.Precision,M.Recall,M.Sensitivity,M.Specificity,M.AUC,M.TP,M.TN,M.FP,M.FN, ...
        'VariableNames',{'Scale','Accuracy','MacroF1','BalancedAccuracy', ...
        'Precision','Recall','Sensitivity','Specificity','AUC','TP','TN','FP','FN'});
    metricRows = [metricRows; row]; %#ok<AGROW>

    [posName,posIdx] = resolvePositiveClass(D.classNames);
    predTable = table(repmat(runIndex,numel(D.test.Y),1), ...
        repmat(string(model.type),numel(D.test.Y),1), ...
        repmat(string(D.scales(s)),numel(D.test.Y),1), ...
        D.test.sampleID,string(D.test.Y),string(YPred), ...
        p.scores(:,posIdx), ...
        'VariableNames',{'Run','Model','Scale','SampleID','TrueClass', ...
        'PredictedClass','PositiveClassProbability'});
    predTable.PositiveClass = repmat(posName,height(predTable),1);
    for k = 1:D.numClasses
        vn = matlab.lang.makeValidName(char("Probability_"+D.classNames(k)));
        predTable.(vn) = p.scores(:,k);
    end
    predRows = [predRows; predTable]; %#ok<AGROW>

    [~,positiveIndex] = resolvePositiveClass(D.classNames);
    negativeIndex = setdiff(1:2,positiveIndex);
    out.confusion{s} = [M.TN M.FP; M.FN M.TP];
    out.confusionClassOrder{s} = [D.classNames(negativeIndex),D.classNames(positiveIndex)];
    out.attention{s} = p.attention;
    out.embeddings{s} = p.embeddings;
end
out.metrics = metricRows;
out.predictions = predRows;
end
