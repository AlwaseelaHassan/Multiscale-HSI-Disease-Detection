function [fig3aRaw,fig3aSummary,fig3bRaw,fig3bSummary,fig3cRaw,fig3cSummary] = ...
    deriveFusionTables(performance,probePerformance,cfg)
%DERIVEFUSIONTABLES Build exactly the raw and summary tables for Fig. 3a-c.
%
% Use one common single-scale BASE model per scale. SR/SSR/SSSR are
% trained only for multiscale configurations, so Fig. 3a compares every
% multiscale hypothesis against the same constituent single-scale reference.

fig3aRaw = buildFusionGainTable(performance,cfg);
fig3bRaw = buildScaleContributionTable(performance,cfg);
fig3cRaw = buildComponentContributionTable(probePerformance,cfg);
fig3aSummary = summarizeEffects(fig3aRaw,["Model","Fusion"],"FusionGain",cfg);
fig3bSummary = summarizeEffects(fig3bRaw,["AddedScale","BaseConfiguration","WithConfiguration"],"IncrementalContribution",cfg);
fig3cSummary = summarizeEffects(fig3cRaw,["Fusion","ContributionType"],"Contribution",cfg);
end

function T = buildFusionGainTable(P,cfg)
% Fusion gain = multiscale model - best common single-scale BASE constituent.
T = table();
for r = unique(P.Run)'
    for m = cfg.modelTypes
        for fc = cfg.fusionCodes
            fusionRow = P(P.Run==r & P.Model==m & P.ConfigCode==fc,:);
            if height(fusionRow)~=1, continue; end
            constituentCodes = constituentSingles(fc);
            for q = 1:numel(cfg.metrics.names)
                metric = cfg.metrics.names(q);
                fusionValue = fusionRow.(char(metric));
                vals = NaN(numel(constituentCodes),1);
                for k = 1:numel(constituentCodes)
                    rr = P(P.Run==r & P.Model=="BASE" & P.ConfigCode==constituentCodes(k),:);
                    if height(rr)==1, vals(k)=rr.(char(metric)); end
                end
                if any(~isfinite(vals)), continue; end
                [bestValue,bestIdx] = max(vals);
                row = table(r,m,string(fusionRow.Configuration),metric,fusionValue, ...
                    constituentName(constituentCodes(bestIdx)),bestValue,fusionValue-bestValue, ...
                    'VariableNames',{'Run','Model','Fusion','Metric','FusionValue', ...
                    'BestSingleScale','BestSingleValue','FusionGain'});
                T = [T; row]; %#ok<AGROW>
            end
        end
    end
end
T = orderByMetric(T,cfg);
end

function T = buildScaleContributionTable(P,cfg)
% SSSR-only directional incremental contribution.
% Single->pair transitions start from the common BASE model.
% Pair->three transitions reuse the already-trained SSSR pair models.
transitions = { ...
    "L","LG","GC","BASE"; ...
    "G","LG","Leaf","BASE"; ...
    "L","LU","UAS","BASE"; ...
    "U","LU","Leaf","BASE"; ...
    "G","GU","UAS","BASE"; ...
    "U","GU","GC","BASE"; ...
    "LG","LGU","UAS","SSSR"; ...
    "LU","LGU","GC","SSSR"; ...
    "GU","LGU","Leaf","SSSR"};
T = table();
for r = unique(P.Run)'
    for i = 1:size(transitions,1)
        baseCode = transitions{i,1}; withCode = transitions{i,2};
        added = transitions{i,3}; baseModel = transitions{i,4};
        base = P(P.Run==r & P.Model==baseModel & P.ConfigCode==baseCode,:);
        with = P(P.Run==r & P.Model=="SSSR" & P.ConfigCode==withCode,:);
        if height(base)~=1 || height(with)~=1, continue; end
        for q = 1:numel(cfg.metrics.names)
            metric = cfg.metrics.names(q);
            baseValue = base.(char(metric)); withValue = with.(char(metric));
            row = table(r,string(added),string(base.Configuration),string(with.Configuration), ...
                string(baseModel),metric,baseValue,withValue,withValue-baseValue, ...
                'VariableNames',{'Run','AddedScale','BaseConfiguration','WithConfiguration', ...
                'BaseModel','Metric','BaseValue','WithValue','IncrementalContribution'});
            T = [T; row]; %#ok<AGROW>
        end
    end
end
T = orderByMetric(T,cfg);
end

function T = buildComponentContributionTable(P,cfg)
% SSSR frozen-representation probes. All three probe heads use the same design.
T = table();
for r = unique(P.Run)'
    for f = cfg.fusionNames
        full = P(P.Run==r & P.Configuration==f & P.Component=="Full",:);
        shared = P(P.Run==r & P.Configuration==f & P.Component=="SharedOnly",:);
        private = P(P.Run==r & P.Configuration==f & P.Component=="PrivateOnly",:);
        if height(full)~=1 || height(shared)~=1 || height(private)~=1, continue; end
        for q = 1:numel(cfg.metrics.names)
            metric = cfg.metrics.names(q);
            row1 = table(r,f,"Private",metric,full.(char(metric)),"SharedOnly",shared.(char(metric)), ...
                full.(char(metric))-shared.(char(metric)), ...
                'VariableNames',{'Run','Fusion','ContributionType','Metric','FullValue', ...
                'ReferenceComponent','ReferenceValue','Contribution'});
            row2 = table(r,f,"Shared",metric,full.(char(metric)),"PrivateOnly",private.(char(metric)), ...
                full.(char(metric))-private.(char(metric)), ...
                'VariableNames',row1.Properties.VariableNames);
            T = [T; row1; row2]; %#ok<AGROW>
        end
    end
end
T = orderByMetric(T,cfg);
end

function S = summarizeEffects(T,groupVars,effectVar,cfg)
S = table();
if isempty(T), return; end
[G,keys] = findgroups(T(:,cellstr(groupVars)));
for g = 1:height(keys)
    maskG = G==g;
    for q = 1:numel(cfg.metrics.names)
        metric = cfg.metrics.names(q);
        x = T.(char(effectVar))(maskG & T.Metric==metric);
        x = x(isfinite(x));
        n = numel(x);
        if n>=2
            mu = mean(x); sd = std(x); se = sd/sqrt(n);
            tcrit = tinv(1-cfg.statistics.alpha/2,n-1);
            lo = mu-tcrit*se; hi = mu+tcrit*se;
            [~,p] = ttest(x,0,'Alpha',cfg.statistics.alpha);
        elseif n==1
            mu=x; lo=NaN; hi=NaN; p=NaN;
        else
            mu=NaN; lo=NaN; hi=NaN; p=NaN;
        end
        row = keys(g,:);
        row.Metric = metric; row.N = n; row.MeanEffect = mu;
        row.CI95Lower = lo; row.CI95Upper = hi; row.PValue = p; row.P_Holm = NaN;
        S = [S; row]; %#ok<AGROW>
    end
end
for q = 1:numel(cfg.metrics.names)
    mask = S.Metric==cfg.metrics.names(q);
    S.P_Holm(mask) = holmCorrection(S.PValue(mask));
end
S = orderByMetric(S,cfg);
end

function T = orderByMetric(T,cfg)
if isempty(T), return; end
order = zeros(height(T),1);
for q = 1:numel(cfg.metrics.names)
    order(T.Metric==cfg.metrics.names(q)) = q;
end
T.MetricOrderTemp = order;
sortVars = [{'MetricOrderTemp'}, setdiff(T.Properties.VariableNames,{'MetricOrderTemp','Metric'},'stable')];
T = sortrows(T,sortVars);
T.MetricOrderTemp = [];
end

function codes = constituentSingles(fc)
switch string(fc)
    case "LG", codes=["L","G"];
    case "LU", codes=["L","U"];
    case "GU", codes=["G","U"];
    case "LGU", codes=["L","G","U"];
    otherwise, error('Unknown fusion code %s.',fc);
end
end

function name = constituentName(code)
switch string(code)
    case "L", name="Leaf";
    case "G", name="GC";
    case "U", name="UAS";
    otherwise, name=string(code);
end
end
