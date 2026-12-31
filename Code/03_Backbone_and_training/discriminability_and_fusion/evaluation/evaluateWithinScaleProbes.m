function rows = evaluateWithinScaleProbes(model,D,cfg,runIndex,configCode,configName)
%EVALUATEWITHINSCALEPROBES Quantify disease information retained per scale.
%
% All comparisons use the same frozen ridge-logistic probe. BASE rows come
% from the already-trained single-scale baseline. SR/SSR/SSSR rows come from
% the already-trained three-scale LGU model; no deep model is retrained.

rows = table();

switch model.type
    case "BASE"
        scaleList = model.activeScaleIdx;
    case {"SR","SSR","SSSR"}
        if ~isequal(model.activeScaleIdx,[1 2 3])
            error('Within-scale information for %s must use the trained LGU model.',model.type);
        end
        scaleList = 1:3;
    otherwise
        error('Unsupported model type %s.',model.type);
end

for s = scaleList
    Rtr = extractSingleScaleRepresentation(model,D.train.X,s,cfg);
    Rte = extractSingleScaleRepresentation(model,D.test.X,s,cfg);

    switch model.type
        case "BASE"
            components = "full";
            labels = "Baseline";
        case "SR"
            components = "shared";
            labels = "SR_Shared";
        case "SSR"
            components = "scaleSpecialized";
            labels = "SSR_Specialized";
        case "SSSR"
            components = ["shared","private","full"];
            labels = ["SSSR_Shared","SSSR_ScaleSpecific","SSSR"];
    end

    for q = 1:numel(components)
        field = components(q);
        M = fitProbeAndEvaluate(Rtr.(field),D.train.Y,Rte.(field), ...
            D.test.Y,D.classNames,cfg);
        row = table(runIndex,string(model.type),string(configCode),string(configName), ...
            string(D.scales(s)),string(labels(q)), ...
            M.F1,M.BalancedAccuracy,M.Accuracy,M.AUC,M.Kappa,M.Precision,M.Recall,M.Specificity, ...
            'VariableNames',{'Run','SourceModel','ConfigCode','Configuration','Scale','Representation', ...
            'F1','BalancedAccuracy','Accuracy','AUC','Kappa','Precision','Recall','Specificity'});
        rows = [rows; row]; %#ok<AGROW>
    end
end
end
