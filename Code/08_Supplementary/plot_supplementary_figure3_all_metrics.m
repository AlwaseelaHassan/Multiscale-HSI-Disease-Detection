%% Supplementary Figure 3: Classification metrics
% Mean performance and matched differences from baseline.

%% --------------------------- SETTINGS ----------------------------------
scales = ["Leaf","GC","UAS"];

repCodesA = ["Baseline", ...
             "SR_Shared", ...
             "SSR_Specialized", ...
             "SSSR_Shared", ...
             "SSSR_ScaleSpecific", ...
             "SSSR"];

repLabelsA = ["Baseline", ...
              "SR", ...
              "SSR", ...
              "SSSR-shared", ...
              "SSSR-scale-specific", ...
              "SSSR"];

% Baseline is omitted from Panel B because its effect relative to itself is 0.
repCodesB  = repCodesA(2:end);
repLabelsB = repLabelsA(2:end);

% Preferred metric order. The script keeps only metrics actually present in
% the run-level metrics table and reports any missing metrics.
desiredMetrics = ["Accuracy", ...
                  "Balanced Accuracy", ...
                  "F1", ...
                  "AUC", ...
                  "Kappa", ...
                  "Precision", ...
                  "Recall", ...
                  "Specificity"];

% Nature-style figure geometry (two-column width ~183 mm).
figWidthCm  = 18.3;
figHeightCm = 14.6;
fontName = 'Arial';
axisFontSize = 6.6;
labelFontSize = 7.4;
headerFontSize = 8.2;
panelFontSize = 9.0;
colorbarFontSize = 6.5;

% Color limits.
climA = [0 100];
climB = [-15 15];

% Set true only if you want numbers printed in every heatmap cell.
% For the full eight-metric figure, false is cleaner and more Nature-like.
showValues = true;

%% ---------------------- LOAD CLASSIFICATION METRICS -----------------------------
root = fileparts(fileparts(mfilename('fullpath')));
mode = "computed";
inputFile = fullfile(root,'04_Discriminability_Figure1','results',mode,'within_scale_metrics_by_run.csv');
assert(isfile(inputFile),'Missing input: %s',inputFile);
outDir = fullfile(root,'08_Supplementary','results',"rendered_"+mode);
if ~isfolder(outDir), mkdir(outDir); end
T = readtable(inputFile,'TextType','string','VariableNamingRule','preserve');

scaleVar  = findVar(T,["Scale"]);
repVar    = findVar(T,["Representation","Rep","FeatureRepresentation"]);
metricVar = findVar(T,["Metric"]);
runVar    = findVar(T,["Run","Repeat","Seed","RunID"]);
valueVar  = findValueVar(T,["Value","MetricValue","Score","Accuracy", ...
                            "ProbeValue","Performance"]);

T.(scaleVar)  = string(T.(scaleVar));
T.(repVar)    = string(T.(repVar));
T.(metricVar) = string(T.(metricVar));
T.RunID_Internal = string(T.(runVar));

v = T.(valueVar);
if ~isnumeric(v)
    v = str2double(string(v));
end
T.Value_Internal = double(v);

% Canonicalize metric labels so minor naming differences do not matter.
T.MetricCanonical = strings(height(T),1);
for i = 1:height(T)
    T.MetricCanonical(i) = canonicalMetric(T.(metricVar)(i));
end

% Keep requested scales and representations.
T = T(ismember(string(T.(scaleVar)),scales) & ...
      ismember(string(T.(repVar)),repCodesA),:);

if isempty(T)
    error('No requested Scale/Representation rows remained after filtering.');
end

%% --------------------- DETERMINE AVAILABLE METRICS ---------------------
availableCanonical = unique(T.MetricCanonical,'stable');
metricCanonicalWanted = strings(size(desiredMetrics));
for i = 1:numel(desiredMetrics)
    metricCanonicalWanted(i) = canonicalMetric(desiredMetrics(i));
end

keep = ismember(metricCanonicalWanted,availableCanonical);
metrics = desiredMetrics(keep);
metricCanonical = metricCanonicalWanted(keep);

missing = desiredMetrics(~keep);
if ~isempty(missing)
    fprintf('Metrics not found and therefore skipped: %s\n',strjoin(missing,', '));
end

if isempty(metrics)
    error('None of the requested performance metrics were found in WithinScale_Raw.');
end



%% ---------------- NORMALIZE METRICS TO PERCENT SCALE -------------------
% Convert metrics stored as fractions (0-1) to percent/percentage-point
% scale. This is applied separately by metric, including Kappa.
for m = 1:numel(metricCanonical)
    idx = T.MetricCanonical==metricCanonical(m);
    vals = T.Value_Internal(idx);
    vals = vals(isfinite(vals));
    if ~isempty(vals) && max(abs(vals)) <= 1.5
        T.Value_Internal(idx) = 100 .* T.Value_Internal(idx);
        fprintf('Converted %s from fraction to percent scale.\n',metrics(m));
    end
end

%% ---------------- CHECK FOR DUPLICATE RAW OBSERVATIONS -----------------
% Each raw outcome should occur once per Run x Scale x Representation x Metric.
[G,runG,scaleG,repG,metricG] = findgroups(T.RunID_Internal, ...
                                          string(T.(scaleVar)), ...
                                          string(T.(repVar)), ...
                                          T.MetricCanonical);
counts = splitapply(@numel,T.Value_Internal,G);
if any(counts>1)
    k = find(counts>1,1,'first');
    error(['Duplicate raw rows detected for Run=%s, Scale=%s, Rep=%s, Metric=%s. ' ...
           'Each condition must occur once per run.'], ...
           runG(k),scaleG(k),repG(k),metricG(k));
end

%% ------------------------- BUILD PANEL A -------------------------------
% A{scale}: rows = representations, columns = metrics.
A = cell(numel(scales),1);
for s = 1:numel(scales)
    M = nan(numel(repCodesA),numel(metrics));
    for r = 1:numel(repCodesA)
        for m = 1:numel(metrics)
            idx = string(T.(scaleVar))==scales(s) & ...
                  string(T.(repVar))==repCodesA(r) & ...
                  T.MetricCanonical==metricCanonical(m);
            vals = T.Value_Internal(idx);
            vals = vals(isfinite(vals));
            if ~isempty(vals)
                M(r,m) = mean(vals,'omitnan');
            end
        end
    end
    A{s} = M;
end

%% ------------------------- BUILD PANEL B -------------------------------
% B{scale}: rows = non-baseline representations, columns = metrics.
% Effects are calculated WITHIN matched runs before averaging.
B = cell(numel(scales),1);
for s = 1:numel(scales)
    M = nan(numel(repCodesB),numel(metrics));

    for r = 1:numel(repCodesB)
        for m = 1:numel(metrics)
            baseIdx = string(T.(scaleVar))==scales(s) & ...
                      string(T.(repVar))=="Baseline" & ...
                      T.MetricCanonical==metricCanonical(m);
            repIdx  = string(T.(scaleVar))==scales(s) & ...
                      string(T.(repVar))==repCodesB(r) & ...
                      T.MetricCanonical==metricCanonical(m);

            TB = T(baseIdx,{'RunID_Internal','Value_Internal'});
            TR = T(repIdx, {'RunID_Internal','Value_Internal'});

            TB.Properties.VariableNames = {'Run','Baseline'};
            TR.Properties.VariableNames = {'Run','Method'};

            P = innerjoin(TB,TR,'Keys','Run');
            if ~isempty(P)
                d = P.Method - P.Baseline;
                M(r,m) = mean(d,'omitnan');
            end
        end
    end
    B{s} = M;
end

%% ---------------------- NATURE-FRIENDLY COLORMAPS ----------------------
% Both panels use the same restrained blue/teal -> neutral gray -> brick-red
% palette, matching the visual language of the reference heatmap.
% Panel A maps 0 -> blue, 50 -> neutral gray, 100 -> brick red.
% Panel B maps -15 -> blue, 0 -> neutral gray, +15 -> brick red.
cmapA = referenceNaturePalette(257);
cmapB = referenceNaturePalette(257);

%% ----------------------------- FIGURE ----------------------------------
fig = figure('Color','w', ...
    'Units','centimeters', ...
    'Position',[2 2 figWidthCm figHeightCm], ...
    'PaperPositionMode','auto', ...
    'Renderer','painters');

% Manual positions keep all six heatmaps exactly the same size and prevent
% colorbars from compressing only the rightmost heatmap.
left = 0.115;
rightForPlots = 0.885;
colGap = 0.030;
plotWidth = (rightForPlots-left-2*colGap)/3;

rowHeight = 0.350;
% Reduced gap between panels A and B while increasing vertical heatmap size.
botY = 0.130;
topY = 0.540;   % gap = topY - (botY + rowHeight) = 0.060

axA = gobjects(1,3);
axB = gobjects(1,3);

for s = 1:3
    x0 = left + (s-1)*(plotWidth+colGap);

    % ------------------------- PANEL A ----------------------------------
    axA(s) = axes(fig,'Position',[x0 topY plotWidth rowHeight]);
    hA = imagesc(axA(s),A{s});
    hA.AlphaData = ~isnan(A{s});
    axA(s).Color = [0.94 0.94 0.94];
    colormap(axA(s),cmapA);
    caxis(axA(s),climA);
    styleHeatmapAxes(axA(s),fontName,axisFontSize);

    set(axA(s),'XTick',1:numel(metrics),'XTickLabel',[]);
    set(axA(s),'YTick',1:numel(repLabelsA));
    xlim(axA(s),[0.5 numel(metrics)+0.5]);
    ylim(axA(s),[0.5 numel(repLabelsA)+0.5]);

    if s==1
        set(axA(s),'YTickLabel',repLabelsA,'YTickLabelRotation',45);
        ylabel(axA(s),'Model','FontName',fontName,'FontSize',labelFontSize);
    else
        set(axA(s),'YTickLabel',[]);
    end

    title(axA(s),scales(s), ...
        'FontName',fontName,'FontSize',headerFontSize,'FontWeight','bold');

    if showValues
        addHeatmapValues(axA(s),A{s},climA,cmapA,fontName,5.3);
    end

    % ------------------------- PANEL B ----------------------------------
    axB(s) = axes(fig,'Position',[x0 botY plotWidth rowHeight]);
    hB = imagesc(axB(s),B{s});
    hB.AlphaData = ~isnan(B{s});
    axB(s).Color = [0.94 0.94 0.94];
    colormap(axB(s),cmapB);
    caxis(axB(s),climB);
    styleHeatmapAxes(axB(s),fontName,axisFontSize);

    set(axB(s),'XTick',1:numel(metrics),'XTickLabel',metrics, ...
        'XTickLabelRotation',45);
    set(axB(s),'YTick',1:numel(repLabelsB));
    xlim(axB(s),[0.5 numel(metrics)+0.5]);
    ylim(axB(s),[0.5 numel(repLabelsB)+0.5]);

    if s==1
        set(axB(s),'YTickLabel',repLabelsB,'YTickLabelRotation',45);
        ylabel(axB(s),'Model','FontName',fontName,'FontSize',labelFontSize);
    else
        set(axB(s),'YTickLabel',[]);
    end

    if showValues
        addHeatmapValues(axB(s),B{s},climB,cmapB,fontName,5.3);
    end
end

% Panel labels only; no panel titles.
annotation(fig,'textbox',[0.028 0.900 0.05 0.04], ...
    'String','(a)','EdgeColor','none','FontName',fontName, ...
    'FontWeight','bold','FontSize',panelFontSize, ...
    'HorizontalAlignment','left','VerticalAlignment','middle');

annotation(fig,'textbox',[0.028 0.485 0.05 0.04], ...
    'String','(b)','EdgeColor','none','FontName',fontName, ...
    'FontWeight','bold','FontSize',panelFontSize, ...
    'HorizontalAlignment','left','VerticalAlignment','middle');

% Unified x-axis label for the full figure.
annotation(fig,'textbox',[0.37 0.008 0.30 0.04], ...
    'String','Performance metric','EdgeColor','none', ...
    'FontName',fontName,'FontSize',labelFontSize, ...
    'HorizontalAlignment','center','VerticalAlignment','middle');

%% --------------------------- COLORBARS ---------------------------------
% Separate invisible axes provide one shared colorbar per panel row without
% changing the size of any heatmap.
% Put the invisible anchor axes just LEFT of each colorbar so MATLAB
% places colorbar ticks and labels on the right-hand side.
caxA = axes(fig,'Position',[0.895 topY 0.001 rowHeight],'Visible','off');
colormap(caxA,cmapA);
caxis(caxA,climA);
cbA = colorbar(caxA,'Location','eastoutside');
set(cbA,'Position',[0.915 topY 0.015 rowHeight], ...
    'FontName',fontName,'FontSize',colorbarFontSize, ...
    'Ticks',[0 50 100], ...
    'TickDirection','out');
% AxisLocation is supported in newer MATLAB versions; use it when available.
if isprop(cbA,'AxisLocation')
    cbA.AxisLocation = 'out';
end
cbA.Label.String = 'Mean performance (%)';
cbA.Label.FontName = fontName;
cbA.Label.FontSize = labelFontSize;

caxB = axes(fig,'Position',[0.895 botY 0.001 rowHeight],'Visible','off');
colormap(caxB,cmapB);
caxis(caxB,climB);
cbB = colorbar(caxB,'Location','eastoutside');
set(cbB,'Position',[0.915 botY 0.015 rowHeight], ...
    'FontName',fontName,'FontSize',colorbarFontSize, ...
    'Ticks',[-15 0 15], ...
    'TickDirection','out');
if isprop(cbB,'AxisLocation')
    cbB.AxisLocation = 'out';
end
cbB.Label.String = 'Change from baseline (percentage points)';
cbB.Label.FontName = fontName;
cbB.Label.FontSize = labelFontSize;

fig.Name = 'Supplementary Figure 3 - Classification metrics';
drawnow;

%% =========================== LOCAL FUNCTIONS ============================
function varName = findVar(T,candidates)
    names = string(T.Properties.VariableNames);
    for c = candidates
        k = find(strcmpi(names,c),1);
        if ~isempty(k)
            varName = names(k);
            return;
        end
    end

    normNames = lower(regexprep(names,'[^a-zA-Z0-9]',''));
    for c = candidates
        nc = lower(regexprep(c,'[^a-zA-Z0-9]',''));
        k = find(normNames==nc,1);
        if ~isempty(k)
            varName = names(k);
            return;
        end
    end

    error('Could not find required variable. Tried: %s\nAvailable: %s', ...
        strjoin(candidates,', '),strjoin(names,', '));
end

function varName = findValueVar(T,candidates)
    names = string(T.Properties.VariableNames);

    for c = candidates
        k = find(strcmpi(names,c),1);
        if ~isempty(k)
            varName = names(k);
            return;
        end
    end

    lowerNames = lower(names);
    tokens = ["metricvalue","probevalue","performance","score","value","accuracy"];
    for tok = tokens
        k = find(contains(lowerNames,tok),1);
        if ~isempty(k)
            candidate = names(k);
            x = T.(candidate);
            if isnumeric(x) || all(~isnan(str2double(string(x))) | ismissing(string(x)))
                varName = candidate;
                return;
            end
        end
    end

    excluded = ["run","seed","repeat","fold","subject","id","lower","upper", ...
                "ci","sd","sem","pvalue","p_value","pholm"];
    for k = 1:numel(names)
        nm = lower(names(k));
        if any(contains(nm,excluded))
            continue;
        end
        if isnumeric(T.(names(k)))
            varName = names(k);
            return;
        end
    end

    error('Could not identify the raw performance-value column. Available variables: %s', ...
        strjoin(names,', '));
end

function out = canonicalMetric(x)
% Canonical metric names used only for matching.
    s = lower(regexprep(strtrim(string(x)),'[^a-zA-Z0-9]',''));

    if any(s==["accuracy","acc"])
        out = "accuracy";
    elseif any(s==["balancedaccuracy","balaccuracy","balancedacc","bacc"])
        out = "balancedaccuracy";
    elseif any(s==["f1","f1score","fscore"])
        out = "f1";
    elseif any(s==["auc","auroc","rocauc"])
        out = "auc";
    elseif any(s==["kappa","cohenkappa","cohenskappa"])
        out = "kappa";
    elseif any(s==["precision","ppv","positivepredictivevalue"])
        out = "precision";
    elseif any(s==["recall","sensitivity","tpr","truepositiverate"])
        out = "recall";
    elseif any(s==["specificity","tnr","truenegativerate"])
        out = "specificity";
    else
        out = s;
    end
end

function styleHeatmapAxes(ax,fontName,fontSize)
    set(ax, ...
        'FontName',fontName, ...
        'FontSize',fontSize, ...
        'LineWidth',0.65, ...
        'TickDir','out', ...
        'TickLength',[0 0], ...
        'Box','on', ...
        'YDir','normal', ...
        'Layer','top');
end

function cmap = referenceNaturePalette(n)
% Restrained diverging palette inspired by the supplied reference figure.
% Dark navy/teal for low values, a neutral warm gray at the midpoint, and
% muted salmon/brick red for high values. Designed for white backgrounds
% and print-friendly contrast without overly saturated colors.
    anchors = [
        0.08 0.25 0.34   % deep blue-teal
        0.18 0.43 0.52   % muted teal-blue
        0.43 0.62 0.66   % blue-gray
        0.69 0.68 0.66   % neutral gray
        0.78 0.54 0.48   % muted salmon
        0.80 0.31 0.25]; % brick red
    x = linspace(0,1,size(anchors,1));
    xi = linspace(0,1,n);
    cmap = interp1(x,anchors,xi,'pchip');
    cmap = min(max(cmap,0),1);
end

function addHeatmapValues(ax,M,limits,cmap,fontName,fontSize)
% Print one-decimal values in each heatmap cell. Text switches between
% black and white based on the luminance of the mapped cell color.
    nC = size(cmap,1);
    for r = 1:size(M,1)
        for c = 1:size(M,2)
            v = M(r,c);
            if ~isfinite(v)
                continue;
            end

            t = (v-limits(1))/(limits(2)-limits(1));
            t = min(max(t,0),1);
            idx = 1 + round(t*(nC-1));
            rgb = cmap(idx,:);

            % Relative luminance approximation for text contrast.
            lum = 0.2126*rgb(1) + 0.7152*rgb(2) + 0.0722*rgb(3);
            if lum < 0.52
                txtColor = [1 1 1];
            else
                txtColor = [0.08 0.08 0.08];
            end

            text(ax,c,r,sprintf('%.1f',v), ...
                'HorizontalAlignment','center', ...
                'VerticalAlignment','middle', ...
                'FontName',fontName, ...
                'FontSize',fontSize, ...
                'FontWeight','normal', ...
                'Color',txtColor, ...
                'Clipping','on');
        end
    end
end
