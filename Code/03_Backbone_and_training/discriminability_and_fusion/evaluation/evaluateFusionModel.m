function M = evaluateFusionModel(model,Xall,Y,classNames,cfg)
%EVALUATEFUSIONMODEL Evaluate one trained fusion model.
p = predictFusionModel(model,Xall,cfg,false);
YPred = categorical(classNames(p.predictedIndex),classNames);
M = calculateBinaryMetrics(Y,YPred,p.scores,classNames);
end
