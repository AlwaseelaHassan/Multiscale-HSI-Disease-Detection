function plot_representation_evidence(embeddingFile,outputFolder)
% Representation-level evidence for shared and scale-specific disease information
% =========================================================================
% Recreates the conceptual representation-level figure:
%   A) Cross-scale disease classification using linear probes on frozen z
%   B) Scale predictability from frozen z
%   C) 2-D embedding visualization by disease class and scale
%   D) Disease-direction consistency + cosine-similarity table
%
% Expected embedding table (LONG format):
%   Run, Model, Scale, Branch, Class, SampleID, FeatureIndex, EmbeddingValue
%
% Or WIDE format:
%   Run, Model, Scale, Branch, Class, SampleID, F1, F2, ..., FD
%
% Model/branch conventions:
%   SR  : Branch = shared (or the only branch)
%   SSR : Branch = scaleSpecialized (or the only branch)
%   SSSR : Branch = shared or private
%
% If embeddingFile is omitted, the code recursively searches for:
%   Embeddings_Long.csv, Representation_Long.csv, LatentEmbeddings_Long.csv
%
% The code uses a matched 70/30 plot-grouped probe split per run,
% applied across Leaf, GC and UAS.
%
% UMAP:
%   Figure C/D use MATLAB's built-in umap() function, following the same
%   syntax as: umap(X,EmbeddingDensity=1,NumNeighbors=15,...).
%   Figure C uses all runs. Runs are aligned first in the ORIGINAL latent
%   space to a representative reference run using matched samples, then one
%   joint UMAP is computed.
% =========================================================================

%% SETTINGS
cfg.fontName = 'Arial';
cfg.axisFontSize = 8;
cfg.labelFontSize = 9;
cfg.titleFontSize = 10;
cfg.headerFontSize = 10.5;
cfg.holdout = 0.30;
cfg.baseSeed = 1729;
if nargin < 2 || isempty(outputFolder), outputFolder=fullfile(fileparts(mfilename('fullpath')),'results','rendered_computed'); end
cfg.outputFolder = char(outputFolder);
cfg.scales = {'Leaf','GC','UAS'};
% Categorical color palette.
% The palette is intentionally saturated enough for dense points but avoids
% fluorescent colors and remains distinct when printed.
cfg.scaleColors = [ ...
    0.00 0.62 0.45; ... % Leaf - green
    0.93 0.55 0.13; ... % GC   - ochre/orange
    0.23 0.46 0.82];    % UAS  - blue
cfg.scaleMarkers = {'o','s','^'};
cfg.repColors = [ ...
    0.18 0.62 0.72; ... % SR         - teal
    0.93 0.36 0.36; ... % SSR        - coral
    0.18 0.65 0.34; ... % SSSR shared - green
    0.56 0.39 0.72];    % SSSR private- purple
cfg.pointSize = 7;
cfg.pointAlpha = 0.34;

% MATLAB UMAP settings.
cfg.umapEmbeddingDensity = 1.0;
cfg.umapNumNeighbors = 15;
cfg.umapReproducible = false;

if nargin < 1 || isempty(embeddingFile)
    embeddingFile = pwd;
end
embeddingFile = char(string(embeddingFile));

E = loadEmbeddingSource(embeddingFile);
validateEmbeddingTable(E);

if ~exist(cfg.outputFolder,'dir')
    mkdir(cfg.outputFolder);
end

repNames = {'SR','SSR','SSSR-shared','SSSR-scale-specific'};
repKeys  = {'SR','SSR','SSSR_shared','SSSR_private'};

%% A. CROSS-SCALE DISEASE CLASSIFICATION
Araw = table();
for r = 1:4
    Er = selectRepresentation(E,repKeys{r});
    runs = unique(Er.Run);
    for rr = 1:numel(runs)
        runID = runs(rr);
        R = Er(Er.Run==runID,:);
        [trainIDs,testIDs] = matchedSplit(R,cfg.holdout,cfg.baseSeed+runSeed(runID));
        for i = 1:3
            for j = 1:3
                [acc,nTr,nTe] = diseaseProbe(R,cfg.scales{i},cfg.scales{j},trainIDs,testIDs);
                row = table(runID,string(repNames{r}),string(cfg.scales{i}),string(cfg.scales{j}),acc,nTr,nTe, ...
                    'VariableNames',{'Run','Representation','TrainScale','TestScale','Accuracy','NTrain','NTest'});
                Araw = [Araw; row]; %#ok<AGROW>
            end
        end
    end
end
Amean = summarizeA(Araw,repNames,cfg.scales);
figA = drawFigureA(Amean,repNames,cfg);
drawnow;

%% B. SCALE PREDICTABILITY
Braw = table();
for r = 1:4
    Er = selectRepresentation(E,repKeys{r});
    runs = unique(Er.Run);
    for rr = 1:numel(runs)
        runID = runs(rr);
        R = Er(Er.Run==runID,:);
        [trainIDs,testIDs] = matchedSplit(R,cfg.holdout,cfg.baseSeed+1000+runSeed(runID));
        [acc,nTr,nTe] = scaleProbe(R,trainIDs,testIDs);
        row = table(runID,string(repNames{r}),acc,nTr,nTe, ...
            'VariableNames',{'Run','Representation','ScaleAccuracy','NTrain','NTest'});
        Braw = [Braw; row]; %#ok<AGROW>
    end
end
Bsummary = summarizeB(Braw,repNames);
figB = drawFigureB(Bsummary,cfg);
drawnow;

%% REFERENCE RUN FOR ALIGNING ALL-RUN UMAP PROJECTIONS
% Figure C uses all runs. Align latent representations using matched samples
% before computing a joint UMAP.
repRun = representativeRun(Araw);


%% C. EMBEDDING SPACE - ALL RUNS, UMAP ONLY, NO ELLIPSES
Cdata = table();
Cproj = cell(4,1);
Cmethod = repmat("UMAP",4,1);
for r = 1:4
    Rall = selectRepresentation(E,repKeys{r});
    [Y,M] = projectAllRunsUMAPAligned(Rall,repRun,cfg.baseSeed+r,cfg);
    Cproj{r}.Y = Y;
    Cproj{r}.meta = M;
    n = size(Y,1);
    block = table( ...
        repmat(string(repNames{r}),n,1),M.Run,M.Scale,M.Class,M.SampleID, ...
        Y(:,1),Y(:,2),repmat("UMAP",n,1), ...
        'VariableNames',{'Representation','Run','Scale','Class','SampleID','Dim1','Dim2','ProjectionMethod'});
    Cdata = [Cdata; block]; %#ok<AGROW>
end
figC = drawFigureC(Cproj,repNames,Cmethod,cfg);
drawnow;

%% D. DISEASE DIRECTION + TABLE
Dnames = {'SR','SSSR-shared','SSSR-scale-specific'};
Dkeys  = {'SR','SSSR_shared','SSSR_private'};
Drows = table();
Dplot = cell(3,1);
for r = 1:3
    Rall = selectRepresentation(E,Dkeys{r});
    runs = unique(Rall.Run);
    for rr = 1:numel(runs)
        runID = runs(rr);
        R = Rall(Rall.Run==runID,:);
        V = diseaseDirections(R,cfg.scales);
        pairs = [1 2;1 3;2 3];
        for p = 1:3
            s = cosineSim(V{pairs(p,1)},V{pairs(p,2)});
            row = table(runID,string(Dnames{r}),string(cfg.scales{pairs(p,1)}),string(cfg.scales{pairs(p,2)}),s, ...
                'VariableNames',{'Run','Representation','Scale1','Scale2','CosineSimilarity'});
            Drows = [Drows; row]; %#ok<AGROW>
        end
    end
    idx = find(strcmp(repNames,Dnames{r}),1);
    Dplot{r} = Cproj{idx};
end
Dsummary = summarizeD(Drows,Dnames);
figD = drawFigureD(Dplot,Dsummary,Dnames,Cmethod,cfg);
drawnow;


end

%% =============================== FIGURE A ===============================
function fig = drawFigureA(T,repNames,cfg)
fig = figure('Color','w','Units','centimeters','Position',[2 2 18.3 6.5], ...
    'PaperPositionMode','auto','Renderer','painters','Name','Figure 4a','NumberTitle','off');
pos = [0.055 0.20 0.195 0.68;0.285 0.20 0.195 0.68;0.535 0.20 0.195 0.68;0.765 0.20 0.195 0.68];
for r = 1:4
    ax = axes('Parent',fig,'Units','normalized','Position',pos(r,:));
    M = nan(3,3);
    for i = 1:3
        for j = 1:3
            q = strcmpi(T.Representation,repNames{r}) & ...
                strcmpi(T.TrainScale,cfg.scales{i}) & ...
                strcmpi(T.TestScale,cfg.scales{j});
            if any(q)
                M(i,j) = T.MeanAccuracy(find(q,1));
            end
        end
    end
    imagesc(ax,M);
    axis(ax,'image');
    caxis(ax,[0 1]);
    colormap(ax,natureHeatmap(256));
    set(ax,'FontName',cfg.fontName,'FontSize',cfg.axisFontSize, ...
        'LineWidth',0.65,'TickDir','out','Box','on', ...
        'XTick',1:3,'YTick',1:3,'XTickLabel',cfg.scales);
    if r==1
        set(ax,'YTickLabel',cfg.scales);
        ylabel(ax,'Train scale','FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
    else
        set(ax,'YTickLabel',{});
    end
    xlabel(ax,'Test scale','FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
    title(ax,repNames{r}, ...
        'FontName',cfg.fontName,'FontSize',cfg.titleFontSize, ...
        'FontWeight','normal','Color',[0.10 0.10 0.10]);
    for i = 1:3
        for j = 1:3
            if isfinite(M(i,j))
                tc = [0.08 0.08 0.08];
                if M(i,j)>=0.58
                    tc = [1 1 1];
                end
                text(ax,j,i,sprintf('%.2f',M(i,j)), ...
                    'HorizontalAlignment','center','VerticalAlignment','middle', ...
                    'FontName',cfg.fontName,'FontSize',8,'Color',tc);
            end
        end
    end
end
axc = axes('Parent',fig,'Units','normalized','Position',[0.40 0.075 0.22 0.025]);
imagesc(axc,[0 1],[0 1],linspace(0,1,256));
colormap(axc,natureHeatmap(256));
caxis(axc,[0 1]);
set(axc,'YTick',[],'XTick',[0 0.5 1],'XTickLabel',{'0','0.5','1'}, ...
    'FontName',cfg.fontName,'FontSize',7,'Box','on','TickDir','out');
text(axc,-0.08,0.5,'Accuracy','Units','normalized','HorizontalAlignment','right', ...
    'VerticalAlignment','middle','FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
end

%% =============================== FIGURE B ===============================
function fig = drawFigureB(S,cfg)
fig = figure('Color','w','Units','centimeters','Position',[2 2 9.5 6.5], ...
    'PaperPositionMode','auto','Renderer','painters','Name','Figure 4b','NumberTitle','off');
ax = axes('Parent',fig,'Units','normalized','Position',[0.16 0.18 0.80 0.69]);
x = 1:4;
m = 100*S.MeanAccuracy(:);
lo = 100*S.CI95_Lower(:);
hi = 100*S.CI95_Upper(:);
b = bar(ax,x,m,0.68,'FaceColor','flat','EdgeColor','none');
for i = 1:4
    b.CData(i,:) = cfg.repColors(i,:);
end
hold(ax,'on');
for i = 1:4
    if isfinite(lo(i)) && isfinite(hi(i))
        errorbar(ax,x(i),m(i),m(i)-lo(i),hi(i)-m(i),'k', ...
            'LineStyle','none','LineWidth',0.9,'CapSize',5);
    end
    yText = max(m(i),hi(i)) + 2.5;
    if ~isfinite(yText)
        yText = m(i) + 2.5;
    end
    text(ax,x(i),yText,sprintf('%.1f',m(i)), ...
        'HorizontalAlignment','center','VerticalAlignment','bottom', ...
        'FontName',cfg.fontName,'FontSize',8,'Clipping','off');
end
plot(ax,[0.5 4.5],[33.333 33.333],'--','Color',[0.45 0.45 0.45], ...
    'LineWidth',0.8,'HandleVisibility','off');
hold(ax,'off');
set(ax,'FontName',cfg.fontName,'FontSize',cfg.axisFontSize,'LineWidth',0.7, ...
    'TickDir','out','Box','off','XTick',1:4, ...
    'XTickLabel',{'SR','SSR','SSSR-shared','SSSR-scale-specific'}, ...
    'YTick',[0 33 50 100],'YTickLabel',{'0','33','50','100'});
ylim(ax,[0 100]);
xlim(ax,[0.5 4.5]);
ylabel(ax,'Scale classification accuracy (%)', ...
    'FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
end

%% =============================== FIGURE C ===============================
function fig = drawFigureC(P,repNames,methods,cfg)
fig = figure('Color','w','Units','centimeters','Position',[2 2 18.3 8.0], ...
    'PaperPositionMode','auto','Renderer','painters','Name','Figure 4c','NumberTitle','off');
% Equal-width axes; axis square below makes every plotting box physically square.
pos = [0.055 0.285 0.190 0.435;0.295 0.285 0.190 0.435;0.535 0.285 0.190 0.435;0.775 0.285 0.190 0.435];
for r = 1:4
    ax = axes('Parent',fig,'Units','normalized','Position',pos(r,:));
    scatterEmbedding(ax,P{r}.Y,P{r}.meta,cfg);
    title(ax,repNames{r}, ...
        'FontName',cfg.fontName,'FontSize',cfg.titleFontSize, ...
        'FontWeight','normal','Color',[0.10 0.10 0.10]);
    xlabel(ax,'UMAP 1','FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
    if r==1
        ylabel(ax,'UMAP 2','FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
    end
    axis(ax,'square');
    hideAxesToolbar(ax);
end
axL = axes('Parent',fig,'Units','normalized','Position',[0.14 0.060 0.72 0.10],'Visible','off');
hideAxesToolbar(axL);
hold(axL,'on');
h1 = scatter(axL,nan,nan,34,'o','MarkerFaceColor','none','MarkerEdgeColor',[0.15 0.15 0.15]);
h2 = scatter(axL,nan,nan,34,'o','MarkerFaceColor',[0.15 0.15 0.15],'MarkerEdgeColor',[0.15 0.15 0.15]);
hs = gobjects(3,1);
for s = 1:3
    hs(s) = scatter(axL,nan,nan,36,cfg.scaleMarkers{s}, ...
        'MarkerFaceColor',cfg.scaleColors(s,:),'MarkerEdgeColor',cfg.scaleColors(s,:));
end
legend(axL,[h1 h2 hs(:)'],{'Healthy','Unhealthy','Leaf','GC','UAS'}, ...
    'Orientation','horizontal','NumColumns',5,'Box','off','Location','north', ...
    'FontName',cfg.fontName,'FontSize',7.5);
end

%% =============================== FIGURE D ===============================
function fig = drawFigureD(P,T,repNames,methods,cfg)
fig = figure('Color','w','Units','centimeters','Position',[2 2 18.3 9.4], ...
    'PaperPositionMode','auto','Renderer','painters','Name','Figure 4d','NumberTitle','off');
% Equal axes; axis square below gives identical square plotting boxes.
pos = [0.080 0.555 0.220 0.365;0.390 0.555 0.220 0.365;0.700 0.555 0.220 0.365];
for r = 1:3
    ax = axes('Parent',fig,'Units','normalized','Position',pos(r,:));
    directionArrows(ax,P{r}.Y,P{r}.meta,cfg);
    title(ax,repNames{r}, ...
        'FontName',cfg.fontName,'FontSize',cfg.titleFontSize, ...
        'FontWeight','normal','Color',[0.10 0.10 0.10]);
    xlabel(ax,'UMAP 1','FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
    if r==1
        ylabel(ax,'UMAP 2','FontName',cfg.fontName,'FontSize',cfg.labelFontSize);
    end
    axis(ax,'square');
    hideAxesToolbar(ax);
end
axL = axes('Parent',fig,'Units','normalized','Position',[0.13 0.435 0.74 0.075],'Visible','off');
hideAxesToolbar(axL);
hold(axL,'on');
hH = scatter(axL,nan,nan,44,'o','MarkerFaceColor','w','MarkerEdgeColor',[0.12 0.12 0.12]);
hU = scatter(axL,nan,nan,44,'o','MarkerFaceColor',[0.12 0.12 0.12],'MarkerEdgeColor',[0.12 0.12 0.12]);
% Dummy line for the disease-direction legend.
hA = plot(axL,nan,nan,'-','Color',[0.12 0.12 0.12],'LineWidth',1.2, ...
    'Marker','>','MarkerSize',5,'MarkerFaceColor',[0.12 0.12 0.12], ...
    'MarkerEdgeColor',[0.12 0.12 0.12]);
hs = gobjects(3,1);
for s = 1:3
    hs(s) = scatter(axL,nan,nan,36,cfg.scaleMarkers{s}, ...
        'MarkerFaceColor',cfg.scaleColors(s,:),'MarkerEdgeColor',cfg.scaleColors(s,:));
end
legend(axL,[hH hU hA hs(:)'], ...
    {'Healthy centroid','Unhealthy centroid','Disease direction','Leaf','GC','UAS'}, ...
    'Orientation','horizontal','NumColumns',3,'Box','off','Location','north', ...
    'FontName',cfg.fontName,'FontSize',7.1);
axT = axes('Parent',fig,'Units','normalized','Position',[0.17 0.065 0.66 0.285]);
hideAxesToolbar(axT);
drawDirectionTable(axT,T,repNames,cfg);
end

%% ============================== PLOTTING ================================
function scatterEmbedding(ax,Y,M,cfg)
hold(ax,'on');
for s = 1:3
    q = strcmpi(M.Scale,cfg.scales{s});
    h = q & strcmpi(M.Class,'Healthy');
    u = q & strcmpi(M.Class,'Unhealthy');
    if any(h)
        scatterNature(ax,Y(h,1),Y(h,2),cfg.pointSize,cfg.scaleMarkers{s}, ...
            'open',cfg.scaleColors(s,:),cfg.pointAlpha);
    end
    if any(u)
        scatterNature(ax,Y(u,1),Y(u,2),cfg.pointSize,cfg.scaleMarkers{s}, ...
            'filled',cfg.scaleColors(s,:),cfg.pointAlpha);
    end
end
set(ax,'FontName',cfg.fontName,'FontSize',cfg.axisFontSize,'LineWidth',0.65, ...
    'TickDir','out','Box','off','XTick',[],'YTick',[]);
axis(ax,'tight');
padAxes(ax,0.045);
axis(ax,'equal');
axis(ax,'square');
hold(ax,'off');
end

function directionArrows(ax,Y,M,cfg)
hold(ax,'on');
for s = 1:3
    q = strcmpi(M.Scale,cfg.scales{s});
    h = q & strcmpi(M.Class,'Healthy');
    u = q & strcmpi(M.Class,'Unhealthy');
    if ~any(h) || ~any(u)
        continue;
    end
    ch = mean(Y(h,:),1);
    cu = mean(Y(u,:),1);
    scatter(ax,ch(1),ch(2),58,cfg.scaleMarkers{s}, ...
        'MarkerFaceColor','w','MarkerEdgeColor',cfg.scaleColors(s,:),'LineWidth',1.25);
    scatter(ax,cu(1),cu(2),58,cfg.scaleMarkers{s}, ...
        'MarkerFaceColor',cfg.scaleColors(s,:),'MarkerEdgeColor',cfg.scaleColors(s,:),'LineWidth',0.9);
  
    quiver(ax,ch(1),ch(2),cu(1)-ch(1),cu(2)-ch(2),0, ...
        'Color',cfg.scaleColors(s,:),'LineWidth',1.55,'MaxHeadSize',0.1);
    
end
set(ax,'FontName',cfg.fontName,'FontSize',cfg.axisFontSize,'LineWidth',0.65, ...
    'TickDir','out','Box','off','XTick',[],'YTick',[]);
axis(ax,'tight');
padAxes(ax,0.10);
axis(ax,'equal');
axis(ax,'square');
hold(ax,'off');
end

function scatterNature(ax,x,y,sz,marker,fillMode,color,alphaValue)
if strcmp(fillMode,'filled')
    h = scatter(ax,x,y,sz,marker,'filled','MarkerFaceColor',color, ...
        'MarkerEdgeColor',color,'LineWidth',0.25);
else
    h = scatter(ax,x,y,sz,marker,'MarkerFaceColor','none', ...
        'MarkerEdgeColor',color,'LineWidth',0.45);
end
try
    h.MarkerFaceAlpha = alphaValue;
    h.MarkerEdgeAlpha = alphaValue;
catch
end
end

function drawDirectionTable(ax,T,repNames,cfg)
cla(ax); hold(ax,'on'); axis(ax,[0 4 0 4]); axis(ax,'off');
rectangle(ax,'Position',[0 0 4 4],'FaceColor','w','EdgeColor',[0.70 0.66 0.76],'LineWidth',0.8);
rectangle(ax,'Position',[0 3.45 4 0.55],'FaceColor',[0.94 0.88 0.97],'EdgeColor',[0.70 0.66 0.76],'LineWidth',0.8);
text(ax,2,3.73,'Cosine similarity of disease direction','HorizontalAlignment','center','FontName',cfg.fontName,'FontSize',9);
xE=[0 1.15 2.10 3.05 4]; yE=[0 0.86 1.72 2.58 3.45];
for x=xE, plot(ax,[x x],[0 3.45],'-','Color',[0.78 0.76 0.82],'LineWidth',0.65); end
for y=yE, plot(ax,[0 4],[y y],'-','Color',[0.78 0.76 0.82],'LineWidth',0.65); end
xc=(xE(1:end-1)+xE(2:end))/2; hdr={'Scale pair','SR','SSSR-shared','SSSR-scale-specific'};
for c=1:4, text(ax,xc(c),3.015,hdr{c},'HorizontalAlignment','center','FontName',cfg.fontName,'FontSize',7.8); end
pairs={{'Leaf','GC'},{'Leaf','UAS'},{'GC','UAS'}}; labels={'Leaf-GC','Leaf-UAS','GC-UAS'}; yc=[2.15 1.29 0.43];
for r=1:3
    text(ax,xc(1),yc(r),labels{r},'HorizontalAlignment','center','FontName',cfg.fontName,'FontSize',7.8);
    for c=1:3
        q=strcmpi(T.Representation,repNames{c}) & strcmpi(T.Scale1,pairs{r}{1}) & strcmpi(T.Scale2,pairs{r}{2});
        str='NA'; if any(q), str=sprintf('%.2f',T.MeanCosine(find(q,1))); end
        text(ax,xc(c+1),yc(r),str,'HorizontalAlignment','center','FontName',cfg.fontName,'FontSize',8.2);
    end
end
hold(ax,'off');
end

%% ================================ PROBES ================================
function [acc,nTr,nTe]=diseaseProbe(R,trScale,teScale,trainIDs,testIDs)
A=R(strcmpi(R.Scale,trScale),:); B=R(strcmpi(R.Scale,teScale),:);
Atr=A(ismember(A.SampleID,trainIDs),:); Bte=B(ismember(B.SampleID,testIDs),:);
if height(Atr)<6 || numel(unique(Atr.Class))<2 || height(Bte)<4 || numel(unique(Bte.Class))<2
    assert(~isGroupedIDs(R.SampleID),'Grouped disease probe lacks sufficient class observations.');
    [Atr,Bte]=fallbackPairSplit(A,B,0.30);
end
[Xtr,Mtr]=embeddingMatrix(Atr); [Xte,Mte]=embeddingMatrix(Bte);
if size(Xtr,2)~=size(Xte,2), error('Embedding dimensions differ for %s -> %s.',trScale,teScale); end
[Xtr,Xte]=standardizeTrainTest(Xtr,Xte); Ytr=categorical(Mtr.Class,{'Healthy','Unhealthy'},{'Healthy','Unhealthy'}); Yte=categorical(Mte.Class,{'Healthy','Unhealthy'},{'Healthy','Unhealthy'});
YP=binaryPredict(Xtr,Ytr,Xte); acc=mean(YP==Yte); nTr=size(Xtr,1); nTe=size(Xte,1);
end

function [acc,nTr,nTe]=scaleProbe(R,trainIDs,testIDs)
Atr=R(ismember(R.SampleID,trainIDs),:); Bte=R(ismember(R.SampleID,testIDs),:);
if height(Atr)<12 || numel(unique(Atr.Scale))<3 || height(Bte)<6 || numel(unique(Bte.Scale))<3
    assert(~isGroupedIDs(R.SampleID),'Grouped scale probe lacks sufficient observations.');
    [tr,te]=simpleSplit(R,0.30,3991); Atr=R(ismember(R.SampleID,tr),:); Bte=R(ismember(R.SampleID,te),:);
end
[Xtr,Mtr]=embeddingMatrix(Atr); [Xte,Mte]=embeddingMatrix(Bte); [Xtr,Xte]=standardizeTrainTest(Xtr,Xte);
Ytr=categorical(Mtr.Scale,{'Leaf','GC','UAS'},{'Leaf','GC','UAS'}); Yte=categorical(Mte.Scale,{'Leaf','GC','UAS'},{'Leaf','GC','UAS'});
learner=templateSVM('KernelFunction','linear','Standardize',false); mdl=fitcecoc(Xtr,Ytr,'Learners',learner,'Coding','onevsall'); YP=predict(mdl,Xte);
acc=mean(YP==Yte); nTr=size(Xtr,1); nTe=size(Xte,1);
end

function YP=binaryPredict(Xtr,Ytr,Xte)
try
    mdl=fitclinear(Xtr,Ytr,'Learner','logistic','Regularization','ridge','Lambda',1e-4); YP=predict(mdl,Xte);
catch
    mdl=fitcsvm(Xtr,Ytr,'KernelFunction','linear','Standardize',false); YP=predict(mdl,Xte);
end
end

%% ================================ SPLITS ================================
function [trainIDs,testIDs]=matchedSplit(R,holdout,seed)
[trainIDs,testIDs]=simpleSplit(R,holdout,seed);
end

function [trainIDs,testIDs]=simpleSplit(R,holdout,seed)
if isGroupedIDs(R.SampleID)
    % The held-out embeddings contain all measurements of each test plot.
    plotID=extractBefore(R.SampleID,"-");
    P=unique(plotID,'stable'); C=strings(numel(P),1);
    for i=1:numel(P)
        labels=unique(R.Class(plotID==P(i)));
        assert(numel(labels)==1,'Inconsistent plot labels in probe data.');
        C(i)=labels;
    end
    old=rng; clean=onCleanup(@()rng(old)); %#ok<NASGU>
    rng(seed,'twister');
    testPlots=strings(0,1); trainPlots=strings(0,1); U=unique(C);
    assert(numel(U)==2,'Both classes are needed in grouped probes.');
    for c=1:numel(U)
        idx=find(C==U(c));
        assert(numel(idx)>=2,'At least two held-out plots per class required.');
        idx=idx(randperm(numel(idx)));
        nt=min(numel(idx)-1,max(1,round(holdout*numel(idx))));
        testPlots=[testPlots;P(idx(1:nt))]; %#ok<AGROW>
        trainPlots=[trainPlots;P(idx(nt+1:end))]; %#ok<AGROW>
    end
    assert(isempty(intersect(trainPlots,testPlots)),'Probe plot leakage detected.');
    trainIDs=unique(R.SampleID(ismember(plotID,trainPlots)));
    testIDs=unique(R.SampleID(ismember(plotID,testPlots)));
    return
end
IDs=unique(R.SampleID); C=strings(numel(IDs),1);
for i=1:numel(IDs), C(i)=R.Class(find(R.SampleID==IDs(i),1)); end
trainIDs=strings(0,1); testIDs=strings(0,1); old=rng; clean=onCleanup(@()rng(old)); %#ok<NASGU> 
rng(seed,'twister'); U=unique(C);
for c=1:numel(U)
    idx=find(C==U(c)); idx=idx(randperm(numel(idx))); nt=max(1,round(holdout*numel(idx))); if numel(idx)>2, nt=min(nt,numel(idx)-2); end
    testIDs=[testIDs;IDs(idx(1:nt))]; trainIDs=[trainIDs;IDs(idx(nt+1:end))]; %#ok<AGROW>
end
end

function tf=isGroupedIDs(ids)
matches=~cellfun(@isempty,regexp(cellstr(ids),'^P[0-9]+-[1-3]$','once'));
assert(all(matches)||~any(matches),'Inconsistent sample identifier formats.');
tf=all(matches);
end

function [Atr,Bte]=fallbackPairSplit(A,B,holdout)
[tr,~]=simpleSplit(A,holdout,991); [~,te]=simpleSplit(B,holdout,1991); te=setdiff(te,tr); if isempty(te), [~,te]=simpleSplit(B,holdout,2991); end
Atr=A(ismember(A.SampleID,tr),:); Bte=B(ismember(B.SampleID,te),:);
end

%% ============================== SUMMARIES ===============================
function S=summarizeA(T,repNames,scales)
S=table();
for r=1:numel(repNames), for i=1:3, for j=1:3
    q=strcmpi(T.Representation,repNames{r}) & strcmpi(T.TrainScale,scales{i}) & strcmpi(T.TestScale,scales{j}); v=T.Accuracy(q); v=v(isfinite(v)); [m,sd,lo,hi]=stats(v);
    S=[S;table(string(repNames{r}),string(scales{i}),string(scales{j}),numel(v),m,sd,lo,hi,'VariableNames',{'Representation','TrainScale','TestScale','N','MeanAccuracy','SD','CI95_Lower','CI95_Upper'})]; %#ok<AGROW>
end,end,end
end

function S=summarizeB(T,repNames)
S=table();
for r=1:numel(repNames)
    q=strcmpi(T.Representation,repNames{r}); v=T.ScaleAccuracy(q); v=v(isfinite(v)); [m,sd,lo,hi]=stats(v);
    S=[S;table(string(repNames{r}),numel(v),m,sd,lo,hi,'VariableNames',{'Representation','N','MeanAccuracy','SD','CI95_Lower','CI95_Upper'})]; %#ok<AGROW>
end
end

function S=summarizeD(T,repNames)
pairs={{'Leaf','GC'},{'Leaf','UAS'},{'GC','UAS'}}; S=table();
for r=1:numel(repNames), for p=1:3
    q=strcmpi(T.Representation,repNames{r}) & strcmpi(T.Scale1,pairs{p}{1}) & strcmpi(T.Scale2,pairs{p}{2}); v=T.CosineSimilarity(q); v=v(isfinite(v)); [m,sd,lo,hi]=stats(v);
    S=[S;table(string(repNames{r}),string(pairs{p}{1}),string(pairs{p}{2}),numel(v),m,sd,lo,hi,'VariableNames',{'Representation','Scale1','Scale2','N','MeanCosine','SD','CI95_Lower','CI95_Upper'})]; %#ok<AGROW>
end,end
end

function [m,sd,lo,hi]=stats(v)
if isempty(v), m=NaN;sd=NaN;lo=NaN;hi=NaN;return; end
m=mean(v); if numel(v)==1, sd=0;lo=NaN;hi=NaN;return; end
sd=std(v,0); se=sd/sqrt(numel(v)); tc=tcrit95(numel(v)-1); lo=m-tc*se; hi=m+tc*se;
end

%% ========================== DISEASE DIRECTION ===========================
function V=diseaseDirections(R,scales)
V=cell(3,1);
for s=1:3
    Q=R(strcmpi(R.Scale,scales{s}),:); [X,M]=embeddingMatrix(Q); h=strcmpi(M.Class,'Healthy'); u=strcmpi(M.Class,'Unhealthy');
    if ~any(h)||~any(u), V{s}=nan(1,size(X,2)); else, V{s}=mean(X(u,:),1)-mean(X(h,:),1); end
end
end

function s=cosineSim(a,b)
a=a(:);b=b(:); q=isfinite(a)&isfinite(b); a=a(q);b=b(q); den=norm(a)*norm(b); if isempty(a)||den<=eps, s=NaN; else, s=dot(a,b)/den; end
end

%% ============================== PROJECTION ==============================
function [Yall,Mall] = projectAllRunsUMAPAligned(Rall,referenceRun,seed,cfg)
% Align runs in the original latent space before computing a single joint UMAP.

runs = unique(Rall.Run);
if isempty(runs)
    error('No runs available for UMAP projection.');
end
if ~any(runs==referenceRun)
    referenceRun = runs(1);
end

Rref = Rall(Rall.Run==referenceRun,:);
[Xref,Mref] = embeddingMatrix(Rref);
Xref = standardizeAll(Xref);

Xall = Xref;
Mall = Mref;

for i = 1:numel(runs)
    runID = runs(i);
    if runID==referenceRun
        continue;
    end
    Ri = Rall(Rall.Run==runID,:);
    [Xi,Mi] = embeddingMatrix(Ri);
    Xi = standardizeAll(Xi);
    if size(Xi,2)~=size(Xref,2)
        error('Embedding dimension differs between runs.');
    end
    Xi = alignLatentToReference(Xi,Mi,Xref,Mref);
    Xall = [Xall; Xi]; %#ok<AGROW>
    Mall = [Mall; Mi]; %#ok<AGROW>
end

Yall = projectUMAPBuiltIn(Xall,seed,cfg);
end

function Xaligned = alignLatentToReference(X,M,Xref,Mref)
key = M.Scale + "|" + M.Class + "|" + M.SampleID;
keyRef = Mref.Scale + "|" + Mref.Class + "|" + Mref.SampleID;
[~,ia,ib] = intersect(key,keyRef,'stable');

if numel(ia)>=6
    A = X(ia,:);
    B = Xref(ib,:);
else
    [A,B] = matchedLatentCentroids(X,M,Xref,Mref);
end

if size(A,1)<3
    warning(['Run %s has too few common anchors for latent-space alignment. ' ...
        'Using standardized embeddings without rotation.'],char(M.Run(1)));
    Xaligned = X;
    return;
end

muA = mean(A,1);
muB = mean(B,1);
Ac = A-muA;
Bc = B-muB;
[U,S,V] = svd(Ac'*Bc,'econ');
R = U*V';
den = sum(Ac(:).^2);
if den<=eps
    sf = 1;
else
    sf = trace(S)/den;
end
if ~isfinite(sf) || sf<0.25 || sf>4
    sf = 1;
end
Xaligned = sf*(X-muA)*R + muB;
end

function [A,B] = matchedLatentCentroids(X,M,Xref,Mref)
groups = ["Leaf|Healthy","Leaf|Unhealthy", ...
          "GC|Healthy","GC|Unhealthy", ...
          "UAS|Healthy","UAS|Unhealthy"];
A = zeros(0,size(X,2));
B = zeros(0,size(Xref,2));
key = M.Scale + "|" + M.Class;
keyRef = Mref.Scale + "|" + Mref.Class;
for i = 1:numel(groups)
    q = key==groups(i);
    qr = keyRef==groups(i);
    if any(q) && any(qr)
        A(end+1,:) = mean(X(q,:),1); %#ok<AGROW>
        B(end+1,:) = mean(Xref(qr,:),1); %#ok<AGROW>
    end
end
end

function Y = projectUMAPBuiltIn(X,seed,cfg)
old = rng;
clean = onCleanup(@()rng(old)); %#ok<NASGU>
rng(seed,'twister');
if isempty(which('umap'))
    error(['MATLAB function umap() was not found. Ensure the toolbox containing ' ...
        'umap is installed and available on the MATLAB path.']);
end
n = size(X,1);
if n<4
    error('UMAP requires more samples; only %d embeddings were available.',n);
end
numNeighbors = min(cfg.umapNumNeighbors,n-1);
numNeighbors = max(2,numNeighbors);
try
    Y = umap(X, ...
        'EmbeddingDensity',cfg.umapEmbeddingDensity, ...
        'NumNeighbors',numNeighbors, ...
        'Reproducible',cfg.umapReproducible);
catch ME
    error('MATLAB umap() failed: %s',char(ME.message));
end
Y = double(Y);
if size(Y,2)<2 || any(~isfinite(Y(:)))
    error('MATLAB umap() did not return a finite N-by-2 coordinate matrix.');
end
Y = Y(:,1:2);
end

%% ========================== REPRESENTATIONS =============================
function R=selectRepresentation(E,key)
switch key
    case 'SR', model="SR"; mode="sr";
    case 'SSR', model="SSR"; mode="ssr";
    case 'SSSR_shared', model="SSSR"; mode="shared";
    case 'SSSR_private', model="SSSR"; mode="private";
end
R=E(E.Model==model,:); bc=canon(R.Branch);
switch mode
    case 'shared', keep=bc=="shared";
    case 'private', keep=bc=="private";
    case 'sr'
        if any(bc=="shared"), keep=bc=="shared"; elseif numel(unique(bc))==1, keep=true(height(R),1); else, error('Ambiguous SR branches.'); end
    case 'ssr'
        pref=["scalespecialized","specialized","specific","scalespecific","mixed"]; keep=false(height(R),1); found=false;
        for k=1:numel(pref), if any(bc==pref(k)), keep=bc==pref(k); found=true; break; end, end
        if ~found, if numel(unique(bc))==1, keep=true(height(R),1); else, error('Ambiguous SSR branches.'); end, end
end
R=R(keep,:); if isempty(R), error('No data for %s.',key); end
end

function [X,M]=embeddingMatrix(T)
n=height(T); d=cellfun(@numel,T.Embedding); if numel(unique(d))~=1, error('Inconsistent embedding dimensions.'); end
X=zeros(n,d(1)); for i=1:n, X(i,:)=double(T.Embedding{i}(:)'); end
q=all(isfinite(X),2); X=X(q,:); M=T(q,{'Run','Model','Scale','Branch','Class','SampleID'});
end

function [A,B]=standardizeTrainTest(A,B)
mu=mean(A,1); sd=std(A,0,1); sd(~isfinite(sd)|sd<eps)=1; A=(A-mu)./sd; B=(B-mu)./sd; A(~isfinite(A))=0;B(~isfinite(B))=0;
end
function X=standardizeAll(X)
mu=mean(X,1); sd=std(X,0,1); sd(~isfinite(sd)|sd<eps)=1; X=(X-mu)./sd; X(~isfinite(X))=0;
end

%% =============================== LOADER ================================
function E=loadEmbeddingSource(source)
if isfile(source)
    E=readEmbeddingTable(source);
    return;
end
if ~isfolder(source)
    error('Embedding source does not exist: %s',source);
end
D=dir(fullfile(source,'**','*.csv'));
parts={};
for i=1:numel(D)
    nm=lower(D(i).name);
    if ~(contains(nm,'embed') || contains(nm,'represent') || contains(nm,'latent'))
        continue;
    end
    f=fullfile(D(i).folder,D(i).name);
    try
        Q=readEmbeddingTable(f);
        if ~isempty(Q)
            parts{end+1,1}=Q; %#ok<AGROW>

        end
    catch
    end
end
if isempty(parts)
    error(['No usable embedding CSV was found under:\n%s\n\n' ...
        'Use LONG columns: Run,Model,Scale,Branch,Class,SampleID,FeatureIndex,EmbeddingValue\n' ...
        'or WIDE columns: Run,Model,Scale,Branch,Class,SampleID,F1,F2,...,FD'],source);
end
E=parts{1};
for i=2:numel(parts)
    E=[E;parts{i}]; %#ok<AGROW>
end
key=E.Run+"|"+E.Model+"|"+E.Scale+"|"+E.Branch+"|"+E.Class+"|"+E.SampleID;
[~,ia]=unique(key,'stable');
E=E(ia,:);
end

function E=readEmbeddingTable(file)
T=readtable(file);
vars=string(T.Properties.VariableNames);
rv=findActualVar(vars,{'run','repeat','repetition'});
mv=findActualVar(vars,{'model','architecture'});
sv=findActualVar(vars,{'scale','domain'});
bv=findActualVar(vars,{'branch','component','representation'});
cv=findActualVar(vars,{'class','label','y','trueclass','truelabel'});
iv=findActualVar(vars,{'sampleid','sample_id','group','id','plotid','plot_id'});
if any(strlength([rv mv sv cv iv])==0)
    error('Embedding table is missing Run/Model/Scale/Class/SampleID metadata.');
end
Run=string(T.(char(rv)));
Model=string(T.(char(mv)));
Scale=string(T.(char(sv)));
Class=string(T.(char(cv)));
SampleID=string(T.(char(iv)));
if strlength(bv)>0
    Branch=string(T.(char(bv)));
else
    Branch=strings(height(T),1);
end
fv=findActualVar(vars,{'featureindex','feature_index','dimension','dim','embeddingindex','embedding_index'});
vv=findActualVar(vars,{'embeddingvalue','embedding_value','representationvalue','representation_value','featurevalue','feature_value','value'});
if strlength(fv)>0 && strlength(vv)>0
    Dim=double(T.(char(fv)));
    Value=double(T.(char(vv)));
    Tmp=table(Run,Model,Scale,Branch,Class,SampleID,Dim,Value);
    [G,K]=findgroups(Tmp(:,1:6));
    ud=sort(unique(Dim));
    Embedding=cell(height(K),1);
    for g=1:height(K)
        x=nan(1,numel(ud));
        q=G==g;
        for k=1:numel(ud)
            z=Value(q & Dim==ud(k));
            z=z(isfinite(z));
            if ~isempty(z)
                x(k)=mean(z);
            end
        end
        Embedding{g}=x;
    end
    E=K;
    E.Embedding=Embedding;
else
    fm=false(size(vars));
    for k=1:numel(vars)
        fm(k)=~isempty(regexpi(char(vars(k)),'^(F|Feature|Embedding|Emb|Dim|Z)_?\d+$','once'));
    end
    if ~any(fm)
        error('No FeatureIndex/EmbeddingValue columns or F1...FD columns found.');
    end
    F=vars(fm);
    X=zeros(height(T),numel(F));
    for k=1:numel(F)
        X(:,k)=double(T.(char(F(k))));
    end
    Embedding=mat2cell(X,ones(height(T),1),size(X,2));
    E=table(Run,Model,Scale,Branch,Class,SampleID,Embedding);
end
E.Model=canonModel(E.Model);
E.Scale=canonScale(E.Scale);
E.Class=canonClass(E.Class);
E.Branch=canonBranch(E.Branch,E.Model);
E.SampleID=string(E.SampleID);
E.Run=string(E.Run);
valid=strlength(E.Model)>0 & strlength(E.Scale)>0 & strlength(E.Class)>0 & strlength(E.SampleID)>0;
E=E(valid,:);
end

function a=findActualVar(vars,candidates)
lv=lower(vars);
a="";
for k=1:numel(candidates)
    j=find(lv==lower(string(candidates{k})),1);
    if ~isempty(j)
        a=vars(j);
        return;
    end
end
end

function validateEmbeddingTable(E)
if ~all(ismember(["SR","SSR","SSSR"],unique(E.Model))), error('Need SR, SSR and SSSR embeddings.'); end
for m=["SR","SSR","SSSR"], q=E(E.Model==m,:); if ~all(ismember(["Leaf","GC","UAS"],unique(q.Scale))), error('%s missing one or more scales.',m); end, end
q=E(E.Model=="SSSR",:); if ~all(ismember(["shared","private"],unique(q.Branch))), error('SSSR must contain shared and private embeddings.'); end
end

function x=canon(s), x=lower(string(s)); x=regexprep(x,'[^a-zA-Z0-9]',''); end
function m=canonModel(x)
s = upper(strtrim(string(x)));
m = strings(size(s));
m(s=="SSSR" | s=="H3") = "SSSR";
m(s=="SSR" | s=="H2") = "SSR";
m(s=="SR" | s=="H1") = "SR";
end
function s=canonScale(x)
z=canon(x); s=strings(size(z)); s(contains(z,'leaf'))="Leaf"; s(contains(z,'ground')|z=="gc")="GC"; s(contains(z,'uas')|contains(z,'uav'))="UAS";
end
function b=canonBranch(x,m)
z=canon(x); b=strings(size(z)); b(contains(z,'private'))="private"; b(contains(z,'specific')|contains(z,'specialized')|contains(z,'scalespecial')|z=="mixed")="scaleSpecialized"; b(contains(z,'shared')|contains(z,'common'))="shared";
for i=1:numel(b), if strlength(b(i))==0, if m(i)=="SR", b(i)="shared"; elseif m(i)=="SSR", b(i)="scaleSpecialized"; else, b(i)="unknown"; end, end, end
end
function c=canonClass(x)
s = lower(strtrim(string(x)));
c = strings(size(s));

unhealthyMask = contains(s,'unhealthy') | contains(s,'diseas') | ...
    s=="1" | s=="positive" | s=="infected";

healthyMask = (contains(s,'healthy') & ~contains(s,'unhealthy')) | ...
    s=="0" | s=="negative" | s=="control";

c(unhealthyMask) = "Unhealthy";
c(healthyMask) = "Healthy";

if any(c=="")
    u = unique(s(c==""));
    if numel(u)==2
        c(s==u(1)) = "Healthy";
        c(s==u(2)) = "Unhealthy";
        warning('Unknown labels mapped alphabetically: %s=Healthy, %s=Unhealthy.', ...
            char(u(1)),char(u(2)));
    end
end
end

%% =============================== HELPERS ================================
function r=representativeRun(A)
runs=unique(A.Run); z=nan(numel(runs),1); for i=1:numel(runs), q=A.Run==runs(i) & ~strcmpi(A.TrainScale,A.TestScale); v=A.Accuracy(q); v=v(isfinite(v)); if ~isempty(v), z(i)=mean(v); end, end
m=mean(z(isfinite(z))); d=abs(z-m); d(~isfinite(d))=inf; [~,k]=min(d); r=runs(k);
end
function s=runSeed(runID)
tok=regexp(char(runID),'\d+','match'); if isempty(tok), s=sum(double(char(runID))); else, s=str2double(tok{end}); end; if ~isfinite(s), s=1; end
end
function tc=tcrit95(df)
v=[12.7062 4.3027 3.1824 2.7764 2.5706 2.4469 2.3646 2.3060 2.2622 2.2281 2.2010 2.1788 2.1604 2.1448 2.1314 2.1199 2.1098 2.1009 2.0930 2.0860 2.0796 2.0739 2.0687 2.0639 2.0595 2.0555 2.0518 2.0484 2.0452 2.0423]; if df<1, tc=NaN; elseif df<=numel(v), tc=v(df); else, tc=1.96; end
end
function cmap = natureHeatmap(n)
% Nature-style sequential map: warm white -> pale cyan -> teal -> deep blue.
% Low values remain light, while high values are dark enough for white text.
if nargin<1
    n = 256;
end
anchors = [ ...
    0.97 0.98 0.99; ...
    0.78 0.86 0.92; ...
    0.49 0.68 0.80; ...
    0.22 0.46 0.64; ...
    0.05 0.22 0.38];
x = linspace(0,1,size(anchors,1));
xi = linspace(0,1,n);
cmap = [ ...
    interp1(x,anchors(:,1),xi,'pchip')', ...
    interp1(x,anchors(:,2),xi,'pchip')', ...
    interp1(x,anchors(:,3),xi,'pchip')'];
cmap = min(max(cmap,0),1);
end

function hideAxesToolbar(ax)
% Hide the floating MATLAB axes toolbar (the three-dot icons in screenshots).
try
    ax.Toolbar.Visible = 'off';
catch
    try
        axtoolbar(ax,{});
    catch
    end
end
try
    disableDefaultInteractivity(ax);
catch
end
end

function padAxes(ax,fraction)
xl = xlim(ax);
yl = ylim(ax);
dx = diff(xl);
dy = diff(yl);
if ~isfinite(dx) || dx<=eps
    dx = 1;
end
if ~isfinite(dy) || dy<=eps
    dy = 1;
end
xlim(ax,xl + [-1 1]*fraction*dx);
ylim(ax,yl + [-1 1]*fraction*dy);
end

