function rows = evaluateSSSRProbes(model,D,cfg,runIndex,configCode,configName)
%EVALUATESSSRPROBES Full/shared/private frozen-representation probe results.
Rtr = extractSSSRRepresentations(model,D.train.X,cfg);
Rte = extractSSSRRepresentations(model,D.test.X,cfg);
components = ["Full","SharedOnly","PrivateOnly"];
fields = ["full","shared","private"];
rows = table();
for c = 1:numel(components)
    M = fitProbeAndEvaluate(Rtr.(fields(c)),D.train.Y,Rte.(fields(c)), ...
        D.test.Y,D.classNames,cfg);
    row = metricsRow(runIndex,"SSSR",configCode,configName,components(c),M);
    rows = [rows; row]; %#ok<AGROW>
end
end

function row = metricsRow(runIndex,model,configCode,configName,component,M)
row = table(runIndex,string(model),string(configCode),string(configName),string(component), ...
    M.F1,M.BalancedAccuracy,M.Accuracy,M.AUC,M.Kappa,M.Precision,M.Recall,M.Specificity, ...
    'VariableNames',{'Run','Model','ConfigCode','Configuration','Component', ...
    'F1','BalancedAccuracy','Accuracy','AUC','Kappa','Precision','Recall','Specificity'});
end
