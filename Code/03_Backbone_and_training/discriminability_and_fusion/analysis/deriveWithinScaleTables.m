function [infoRaw,infoSummary,effectRaw,effectSummary] = deriveWithinScaleTables(W,cfg)
%DERIVEWITHINSCALETABLES Build within-scale information and effect tables.
%
% Within-scale information is measured with an identical frozen logistic
% probe for every representation. Effects are matched within run.

infoRaw = wideMetricsToLong(W,cfg);
infoSummary = summarizeValues(infoRaw,["Scale","Representation"],"Value",cfg);
effectRaw = buildEffects(W,cfg);
effectSummary = summarizeEffects(effectRaw,["EffectGroup","EffectName","Scale"],"Effect",cfg);
end

function T = wideMetricsToLong(W,cfg)
T = table();
for i = 1:height(W)
    for q = 1:numel(cfg.metrics.names)
        metric = cfg.metrics.names(q);
        row = table(W.Run(i),W.SourceModel(i),W.ConfigCode(i),W.Configuration(i), ...
            W.Scale(i),W.Representation(i),metric,W.(char(metric))(i), ...
            'VariableNames',{'Run','SourceModel','ConfigCode','Configuration','Scale', ...
            'Representation','Metric','Value'});
        T = [T; row]; %#ok<AGROW>
    end
end
T = orderByMetric(T,cfg);
end

function T = buildEffects(W,cfg)
T = table();
repsVsBaseline = ["SR_Shared","SSR_Specialized","SSSR_Shared","SSSR_ScaleSpecific","SSSR"];
effectNames = ["SR_Shared_vs_Baseline","SSR_Specialized_vs_Baseline", ...
    "SSSR_Shared_vs_Baseline","SSSR_ScaleSpecific_vs_Baseline","SSSR_vs_Baseline"];

runs = unique(W.Run)';
for r = runs
    for scale = cfg.scales
        base = W(W.Run==r & W.Scale==scale & W.Representation=="Baseline",:);
        if height(base) ~= 1, continue; end
        for j = 1:numel(repsVsBaseline)
            target = W(W.Run==r & W.Scale==scale & W.Representation==repsVsBaseline(j),:);
            if height(target) ~= 1, continue; end
            for q = 1:numel(cfg.metrics.names)
                metric = cfg.metrics.names(q);
                ref = base.(char(metric)); val = target.(char(metric));
                row = table(r,"VsBaseline",effectNames(j),scale,metric, ...
                    "Baseline",ref,repsVsBaseline(j),val,val-ref, ...
                    'VariableNames',{'Run','EffectGroup','EffectName','Scale','Metric', ...
                    'Reference','ReferenceValue','Target','TargetValue','Effect'});
                T = [T; row]; %#ok<AGROW>
            end
        end

        % Within-SSSR component contributions on the same scale.
        full = W(W.Run==r & W.Scale==scale & W.Representation=="SSSR",:);
        shared = W(W.Run==r & W.Scale==scale & W.Representation=="SSSR_Shared",:);
        private = W(W.Run==r & W.Scale==scale & W.Representation=="SSSR_ScaleSpecific",:);
        if height(full)==1 && height(shared)==1 && height(private)==1
            for q = 1:numel(cfg.metrics.names)
                metric = cfg.metrics.names(q);
                rowP = table(r,"SSSRComponent","SSSR_ScaleSpecificContribution",scale,metric, ...
                    "SSSR_Shared",shared.(char(metric)),"SSSR",full.(char(metric)), ...
                    full.(char(metric))-shared.(char(metric)), ...
                    'VariableNames',{'Run','EffectGroup','EffectName','Scale','Metric', ...
                    'Reference','ReferenceValue','Target','TargetValue','Effect'});
                rowS = table(r,"SSSRComponent","SSSR_SharedContribution",scale,metric, ...
                    "SSSR_ScaleSpecific",private.(char(metric)),"SSSR",full.(char(metric)), ...
                    full.(char(metric))-private.(char(metric)), ...
                    'VariableNames',rowP.Properties.VariableNames);
                T = [T; rowP; rowS]; %#ok<AGROW>
            end
        end
    end
end
T = orderByMetric(T,cfg);
end

function S = summarizeValues(T,groupVars,valueVar,cfg)
S = table();
[G,keys] = findgroups(T(:,cellstr(groupVars)));
for g = 1:height(keys)
    maskG = G==g;
    for q = 1:numel(cfg.metrics.names)
        metric = cfg.metrics.names(q);
        x = T.(char(valueVar))(maskG & T.Metric==metric);
        x = x(isfinite(x));
        [n,mu,lo,hi] = meanCI(x,cfg.statistics.alpha);
        row = keys(g,:);
        row.Metric = metric; row.N = n; row.MeanValue = mu;
        row.CI95Lower = lo; row.CI95Upper = hi;
        S = [S; row]; %#ok<AGROW>
    end
end
S = orderByMetric(S,cfg);
end

function S = summarizeEffects(T,groupVars,effectVar,cfg)
S = table();
[G,keys] = findgroups(T(:,cellstr(groupVars)));
for g = 1:height(keys)
    maskG = G==g;
    for q = 1:numel(cfg.metrics.names)
        metric = cfg.metrics.names(q);
        x = T.(char(effectVar))(maskG & T.Metric==metric);
        x = x(isfinite(x));
        [n,mu,lo,hi] = meanCI(x,cfg.statistics.alpha);
        if n>=2
            [~,p] = ttest(x,0,'Alpha',cfg.statistics.alpha);
        else
            p = NaN;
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

function [n,mu,lo,hi] = meanCI(x,alpha)
n = numel(x);
if n>=2
    mu = mean(x); se = std(x)/sqrt(n); tc = tinv(1-alpha/2,n-1);
    lo = mu-tc*se; hi = mu+tc*se;
elseif n==1
    mu=x; lo=NaN; hi=NaN;
else
    mu=NaN; lo=NaN; hi=NaN;
end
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
