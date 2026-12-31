function M = fitProbeAndEvaluate(Xtrain,Ytrain,Xtest,Ytest,classNames,cfg)
%FITPROBEANDEVALUATE Same ridge-logistic probe for every SSSR component.
Ytrain = categorical(string(Ytrain),classNames);
Ytest = categorical(string(Ytest),classNames);
weights = ones(numel(Ytrain),1);
if cfg.probe.useClassWeights
    for k = 1:numel(classNames)
        mask = string(Ytrain)==classNames(k);
        nk = sum(mask);
        if nk==0, error('Probe training set lacks class %s.',classNames(k)); end
        weights(mask) = numel(Ytrain)/(numel(classNames)*nk);
    end
end
mdl = fitclinear(double(Xtrain),Ytrain, ...
    'Learner','logistic','Regularization','ridge','Lambda',cfg.probe.lambda, ...
    'Solver','lbfgs','Weights',weights);
[YPred,score] = predict(mdl,double(Xtest));

% Reorder score columns to the framework class order.
mdlClasses = string(mdl.ClassNames(:));
scoreOrdered = zeros(size(score,1),numel(classNames));
for k = 1:numel(classNames)
    j = find(mdlClasses==classNames(k),1);
    if isempty(j)
        error('Probe score output lacks class %s.',classNames(k));
    end
    scoreOrdered(:,k) = score(:,j);
end
M = calculateBinaryMetrics(Ytest,YPred,scoreOrdered,classNames);
end
