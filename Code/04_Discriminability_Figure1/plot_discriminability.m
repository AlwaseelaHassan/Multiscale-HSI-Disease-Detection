%% Figure 1: Within-scale disease discriminability
% Absolute accuracy and matched differences from baseline.

%% --------------------------- SETTINGS ----------------------------------
metric = "Accuracy";
scales = ["Leaf","GC","UAS"];

repCodes = ["Baseline", ...
            "SR_Shared", ...
            "SSR_Specialized", ...
            "SSSR_Shared", ...
            "SSSR_ScaleSpecific", ...
            "SSSR"];

repLabels = ["Baseline", ...
             "SR", ...
             "SSR", ...
             "SSSR-shared", ...
             "SSSR-scale-specific", ...
             "SSSR"];

% Nature-friendly, colorblind-conscious palette.
% Baseline gray; SR/SSR blues; SSSR components green/orange; SSSR purple.
C = [
    0.45 0.45 0.45;   % Baseline
    0.35 0.67 0.85;   % SR
    0.00 0.45 0.70;   % SSR
    0.00 0.62 0.45;   % SSSR-shared
    0.90 0.50 0.05;   % SSSR-scale-specific
    0.55 0.35 0.70    % SSSR
    ];

% Figure geometry: Nature two-column width ~183 mm.
figWidthCm  = 18.3;
figHeightCm = 13.5;
fontName = 'Arial';
axisFontSize = 7.5;
labelFontSize = 8.5;
legendFontSize = 8.0;
panelFontSize = 9.0;

%% ---------------------- LOAD CLASSIFICATION METRICS -----------------------------
root = fileparts(fileparts(mfilename('fullpath')));
mode = "computed";
inputFile = fullfile(root,'04_Discriminability_Figure1','results',mode,'within_scale_metrics_by_run.csv');
assert(isfile(inputFile),'Missing input: %s',inputFile);
outDir = fullfile(root,'04_Discriminability_Figure1','results',"rendered_"+mode);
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

% Keep Accuracy only.
TA = T(strcmpi(strtrim(T.(metricVar)),metric),:);
if isempty(TA)
    error('No rows with Metric="Accuracy" were found in WithinScale_Raw.');
end

% Convert run IDs to string to support either numeric or text IDs.
runID = string(TA.(runVar));
TA.RunID_Internal = runID;

% Convert performance column to numeric if Excel imported it as text.
yRaw = TA.(valueVar);
if ~isnumeric(yRaw)
    yRaw = str2double(string(yRaw));
end
TA.Value_Internal = double(yRaw);

% Keep only requested scales and representations.
TA = TA(ismember(string(TA.(scaleVar)),scales) & ...
        ismember(string(TA.(repVar)),repCodes),:);

if isempty(TA)
    error('No requested Scale/Representation rows remained after filtering.');
end

% The analysis stores percentage values. If values are fractions, convert to %.
finiteVals = TA.Value_Internal(isfinite(TA.Value_Internal));
if ~isempty(finiteVals) && max(finiteVals) <= 1.5
    TA.Value_Internal = 100 .* TA.Value_Internal;
    fprintf('Accuracy values appeared to be proportions; converted to percent.\n');
end

% Ensure exactly one value per Run x Scale x Representation.
[G,runG,scaleG,repG] = findgroups(TA.RunID_Internal, ...
                                  string(TA.(scaleVar)), ...
                                  string(TA.(repVar)));
counts = splitapply(@numel,TA.Value_Internal,G);
if any(counts > 1)
    bad = find(counts>1,1,'first');
    error(['WithinScale_Raw contains duplicate Accuracy rows for the same ' ...
           'Run x Scale x Representation. Example: Run=%s, Scale=%s, Rep=%s.'], ...
           runG(bad),scaleG(bad),repG(bad));
end

%% ---------------- RUN-MATCHED EFFECTS VS BASELINE -----------------------
% Compute effects directly from run-level results so Panel B preserves the
% paired experimental design: Effect = Representation - Baseline, per run.
TE = table('Size',[0 5], ...
    'VariableTypes',{'string','string','string','string','double'}, ...
    'VariableNames',{'Run','Scale','Representation','Label','Effect'});

for s = 1:numel(scales)
    for j = 2:numel(repCodes)
        B = TA(string(TA.(scaleVar))==scales(s) & ...
               string(TA.(repVar))==repCodes(1), ...
               {'RunID_Internal','Value_Internal'});
        R = TA(string(TA.(scaleVar))==scales(s) & ...
               string(TA.(repVar))==repCodes(j), ...
               {'RunID_Internal','Value_Internal'});

        B.Properties.VariableNames = {'Run','Baseline'};
        R.Properties.VariableNames = {'Run','Method'};
        P = innerjoin(B,R,'Keys','Run');

        if isempty(P)
            warning('No matched runs found for %s / %s.',scales(s),repCodes(j));
            continue;
        end

        tmp = table(P.Run, ...
                    repmat(scales(s),height(P),1), ...
                    repmat(repCodes(j),height(P),1), ...
                    repmat(repLabels(j),height(P),1), ...
                    P.Method-P.Baseline, ...
            'VariableNames',{'Run','Scale','Representation','Label','Effect'});
        TE = [TE; tmp]; %#ok<AGROW>
    end
end

%% ----------------------------- FIGURE -----------------------------------
fig = figure('Color','w', ...
    'Units','centimeters', ...
    'Position',[2 2 figWidthCm figHeightCm], ...
    'PaperPositionMode','auto', ...
    'Renderer','painters');

% Two vertically stacked panels with one shared x-axis.
tl = tiledlayout(fig,2,1, ...
    'TileSpacing','compact', ...
    'Padding','compact');

% Horizontal offsets within each scale group.
offA = linspace(-0.31,0.31,numel(repCodes));
offB = linspace(-0.25,0.25,numel(repCodes)-1);
boxWidthA = 0.090;
boxWidthB = 0.105;

%% ---------------- PANEL A: ABSOLUTE ACCURACY ----------------------------
axA = nexttile(tl,1);
hold(axA,'on');

hLegend = gobjects(numel(repCodes),1);

for j = 1:numel(repCodes)
    xAll = [];
    yAll = [];

    for s = 1:numel(scales)
        idx = string(TA.(scaleVar))==scales(s) & ...
              string(TA.(repVar))==repCodes(j);
        y = TA.Value_Internal(idx);
        y = y(isfinite(y));
        x = repmat(s + offA(j),numel(y),1);

        xAll = [xAll; x]; %#ok<AGROW>
        yAll = [yAll; y]; %#ok<AGROW>
    end

    if isempty(yAll)
        continue;
    end

    hLegend(j) = boxchart(axA,xAll,yAll, ...
        'BoxWidth',boxWidthA, ...
        'BoxFaceColor',C(j,:), ...
        'BoxFaceAlpha',0.72, ...
        'MarkerColor',C(j,:), ...
        'MarkerStyle','.', ...
        'DisplayName',repLabels(j));
end

xlim(axA,[0.55 3.45]);
ylim(axA,[40 90]);
yticks(axA,[40 70 90]);
xticks(axA,1:3);
xticklabels(axA,[]);                % one x-axis: labels only on Panel B
axA.XTickLabel = [];
ylabel(axA,'Accuracy (%)','FontName',fontName,'FontSize',labelFontSize);

styleAxes(axA,fontName,axisFontSize);

% Panel label, not a title.
text(axA,-0.075,1.1,'(a)','Units','normalized', ...
    'FontName',fontName,'FontSize',panelFontSize, ...
    'FontWeight','bold','VerticalAlignment','top', ...
    'Clipping','off');

% Show ONLY this legend, horizontally, inside the top panel.
validLegend = isgraphics(hLegend);
lgd = legend(axA,hLegend(validLegend),repLabels(validLegend), ...
    'Location','northwest', ...
    'Orientation','horizontal', ...
    'NumColumns',sum(validLegend), ...
    'Box','off', ...
    'FontName',fontName, ...
    'FontSize',legendFontSize);
try
    lgd.ItemTokenSize = [10 8];
catch
end

%% ---------------- PANEL B: EFFECT VS BASELINE ---------------------------
axB = nexttile(tl,2);
hold(axB,'on');

for j = 2:numel(repCodes)
    xAll = [];
    yAll = [];

    for s = 1:numel(scales)
        idx = TE.Scale==scales(s) & TE.Representation==repCodes(j);
        y = TE.Effect(idx);
        y = y(isfinite(y));
        x = repmat(s + offB(j-1),numel(y),1);

        xAll = [xAll; x]; %#ok<AGROW>
        yAll = [yAll; y]; %#ok<AGROW>
    end

    if isempty(yAll)
        continue;
    end

    boxchart(axB,xAll,yAll, ...
        'BoxWidth',boxWidthB, ...
        'BoxFaceColor',C(j,:), ...
        'BoxFaceAlpha',0.72, ...
        'MarkerColor',C(j,:), ...
        'MarkerStyle','.', ...
        'HandleVisibility','off');
end

% Zero reference line only; no grid.
yline(axB,0,'--','Color',[0.45 0.45 0.45], ...
    'LineWidth',0.8,'HandleVisibility','off');

xlim(axB,[0.55 3.45]);
ylim(axB,[-20 20]);
yticks(axB,-20:10:20);
axB.YTickLabelMode = 'auto';
xticks(axB,1:3);
xticklabels(axB,scales);

ylabel(axB,'Accuracy change (pp)', ...
    'FontName',fontName,'FontSize',labelFontSize);
xlabel(axB,'Observation scale', ...
    'FontName',fontName,'FontSize',labelFontSize);

styleAxes(axB,fontName,axisFontSize);

text(axB,-0.075,1.1,'(b)','Units','normalized', ...
    'FontName',fontName,'FontSize',panelFontSize, ...
    'FontWeight','bold','VerticalAlignment','top', ...
    'Clipping','off');

% Force identical horizontal geometry for the shared x-axis.
linkaxes([axA axB],'x');

fig.Name = 'Figure 1 - Disease discriminability';
axA.YLabel.Rotation = 90;
axB.YLabel.Rotation = 90;
drawnow;
lgd.Units = 'normalized';
axA.Units = 'normalized';
lgd.Position(1) = axA.Position(1)+0.005;
drawnow;

%% =========================== LOCAL FUNCTIONS ============================
function varName = findVar(T,candidates)
% Find a table variable using case-insensitive exact matching first, then
% normalized matching that ignores spaces, underscores and punctuation.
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
% Find the numeric performance-value column while avoiding IDs and labels.
    names = string(T.Properties.VariableNames);

    % Preferred names first.
    for c = candidates
        k = find(strcmpi(names,c),1);
        if ~isempty(k)
            varName = names(k);
            return;
        end
    end

    % Then variable names containing useful tokens.
    lowerNames = lower(names);
    tokens = ["accuracy","metricvalue","probevalue","performance","score","value"];
    for tok = tokens
        k = find(contains(lowerNames,tok),1);
        if ~isempty(k)
            candidate = names(k);
            v = T.(candidate);
            if isnumeric(v) || all(~isnan(str2double(string(v))) | ismissing(string(v)))
                varName = candidate;
                return;
            end
        end
    end

    % Last-resort numeric column search, excluding likely IDs/statistics.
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

    error('Could not identify the raw Accuracy/value column. Available variables: %s', ...
        strjoin(names,', '));
end

function styleAxes(ax,fontName,fontSize)
% Restrained Nature-style axes.
    set(ax, ...
        'FontName',fontName, ...
        'FontSize',fontSize, ...
        'LineWidth',0.8, ...
        'TickDir','out', ...
        'TickLength',[0.012 0.012], ...
        'Box','off', ...
        'XGrid','off', ...
        'YGrid','off', ...
        'Layer','top');
end
