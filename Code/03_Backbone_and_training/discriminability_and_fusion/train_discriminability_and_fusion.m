%% Disease discriminability and multiscale fusion
% Figure 3 + within-scale information, with strict model reuse.
%
% UNIQUE DEEP MODELS PER RUN (15 total):
%   3 common single-scale baselines: Leaf, GC, UAS
%   4 SR multiscale models:  LG, LU, GU, LGU
%   4 SSR multiscale models: LG, LU, GU, LGU
%   4 SSSR multiscale models: LG, LU, GU, LGU
%
% No SR/SSR/SSSR single-scale models are trained.
% The LGU models already trained for Fig. 3a are REUSED for the within-scale
% information analysis. The SSSR pair/triple models already trained for
% Fig. 3a are REUSED for Fig. 3b and Fig. 3c.
%
% Fig. 3a: fusion gain = multiscale fusion - best common single-scale baseline.
% Fig. 3b: SSSR incremental scale contribution.
% Fig. 3c: SSSR shared/private contribution using identical frozen probes.
% Within-scale: identical frozen probes on BASE, SR-LGU, SSR-LGU, SSSR-LGU.
%
% Primary plotted metric: disease-positive F1. All metrics are exported.


rootDir = fileparts(mfilename('fullpath'));
addpath(genpath(rootDir));
addpath(genpath(fullfile(rootDir,"..","shared_spectral_attention")));
addpath(fullfile(rootDir,"..","..","01_Data_and_preprocessing","spectral_input_preprocessing"));
cfg = createDiscriminabilityFusionConfig(rootDir);
if ~isfolder(cfg.outputDir), mkdir(cfg.outputDir); end
if ~isfolder(cfg.cacheDir), mkdir(cfg.cacheDir); end
if ~isfolder(cfg.modelCacheDir), mkdir(cfg.modelCacheDir); end
validateDiscriminabilityFusionEnvironment(cfg);

fprintf('\n============================================================\n');
fprintf('%s\n',cfg.version);
fprintf('Primary plot metric: %s\n',cfg.metrics.primary);
fprintf('Unique experimental deep models per run: 15 (3 BASE + 12 fusion)\n');
fprintf('Every trained model is cached and reused; no duplicate deep training.\n');
fprintf('============================================================\n');

fprintf('\n[1/6] Loading and harmonizing matched Leaf/GC/UAS data...\n');
data = loadMultiscaleData(cfg);
fprintf('Matched samples: %d | common bands: %d\n',data.numSamples,numel(data.wavelengths));
fprintf('Dates: Leaf=%d, GC=%d, UAS=%d\n',data.numDates(1),data.numDates(2),data.numDates(3));

fprintf('\n[2/6] Running architecture preflight (smoke test only; not an experimental model)...\n');
checkDiscriminabilityFusionModels(data,cfg);

partialFile = fullfile(cfg.cacheDir,'DiscriminabilityFusion_partial_state.mat');
performance = emptyPerformanceTable();
probePerformance = emptyProbeTable();
withinScalePerformance = emptyWithinScaleTable();
trainingManifest = emptyManifestTable();
if isfile(partialFile)
    C = load(partialFile);
    if isfield(C,'performance'), performance=C.performance; end
    if isfield(C,'probePerformance'), probePerformance=C.probePerformance; end
    if isfield(C,'withinScalePerformance'), withinScalePerformance=C.withinScalePerformance; end
    if isfield(C,'trainingManifest'), trainingManifest=C.trainingManifest; end
    fprintf('Resume cache loaded: %d direct rows, %d Fig3c probe rows, %d within-scale probe rows.\n', ...
        height(performance),height(probePerformance),height(withinScalePerformance));
end

fprintf('\n[3/6] Training/loading the 15 unique models per run...\n');
for runIndex = 1:cfg.numRuns
    fprintf('\nRUN %02d/%02d\n',runIndex,cfg.numRuns);
    split = createMatchedSplit(data.labels,cfg,runIndex);
    D = prepareRunData(data,split,cfg);

    %% A. Three common single-scale baseline models.
    for c = 1:numel(cfg.baselineCodes)
        code = cfg.baselineCodes(c);
        configName = cfg.baselineNames(c);
        active = cfg.baselineScaleIdx{c};
        seedOffset = 1000 + c;
        [model,source,modelFile] = loadOrTrainCachedModel( ...
            "BASE",active,D,cfg,runIndex,code,seedOffset);
        fprintf('  %-4s %-12s : %s\n',"BASE",configName,source);

        if ~hasPerformance(performance,runIndex,"BASE",code)
            M = evaluateFusionModel(model,D.test.X,D.test.Y,D.classNames,cfg);
            performance = [performance; performanceRow(runIndex,"BASE",code,configName,1,M)]; %#ok<AGROW>
        end

        % Same trained baseline encoder, now frozen and probed. No deep retraining.
        if ~hasWithinRepresentation(withinScalePerformance,runIndex,configName,"Baseline")
            rows = evaluateWithinScaleProbes(model,D,cfg,runIndex,code,configName);
            withinScalePerformance = [withinScalePerformance; rows]; %#ok<AGROW>
        end

        trainingManifest = upsertManifest(trainingManifest,runIndex,"BASE",code, ...
            configName,string(configName),source,string(modelFile), ...
            "Fig3a baseline; Fig3b single-scale base; within-scale baseline");
        savePartial(partialFile,performance,probePerformance,withinScalePerformance,trainingManifest,cfg);
        clear model
    end

    %% B. SR/SSR/SSSR: four multiscale configurations only.
    for m = 1:numel(cfg.modelTypes)
        modelType = cfg.modelTypes(m);
        for c = 1:numel(cfg.fusionCodes)
            code = cfg.fusionCodes(c);
            configName = cfg.fusionNames(c);
            active = cfg.fusionScaleIdx{c};
            seedOffset = 10000*m + 100*c;
            [model,source,modelFile] = loadOrTrainCachedModel( ...
                modelType,active,D,cfg,runIndex,code,seedOffset);
            fprintf('  %-4s %-12s : %s\n',modelType,configName,source);

            if ~hasPerformance(performance,runIndex,modelType,code)
                M = evaluateFusionModel(model,D.test.X,D.test.Y,D.classNames,cfg);
                performance = [performance; performanceRow(runIndex,modelType,code,configName,numel(active),M)]; %#ok<AGROW>
            end

            % Fig. 3c reuses each already-trained SSSR fusion model.
            if modelType=="SSSR" && countProbeRows(probePerformance,runIndex,code) < 3
                rows = evaluateSSSRProbes(model,D,cfg,runIndex,code,configName);
                probePerformance = replaceProbeRows(probePerformance,rows,runIndex,code);
            end

            % Within-scale information uses ONLY the already-trained LGU model.
            % SR: shared representation for Leaf/GC/UAS.
            % SSR: each scale through its own specialized branch.
            % SSSR: shared, private, and shared+private for each scale.
            if code=="LGU"
                expected = expectedWithinRows(modelType);
                if countWithinModelRows(withinScalePerformance,runIndex,modelType) < expected
                    rows = evaluateWithinScaleProbes(model,D,cfg,runIndex,code,configName);
                    withinScalePerformance = replaceWithinModelRows( ...
                        withinScalePerformance,rows,runIndex,modelType);
                end
            end

            reusedFor = "Fig3a";
            if modelType=="SSSR", reusedFor = reusedFor + "; Fig3b; Fig3c"; end
            if code=="LGU", reusedFor = reusedFor + "; within-scale information"; end
            trainingManifest = upsertManifest(trainingManifest,runIndex,modelType,code, ...
                configName,strjoin(D.scales(active),"+"),source,string(modelFile),reusedFor);

            savePartial(partialFile,performance,probePerformance,withinScalePerformance,trainingManifest,cfg);
            clear model
        end
    end
end

fprintf('\n[4/6] Deriving Fig. 3a-c effects from the reused model results...\n');
[aRaw,aSum,bRaw,bSum,cRaw,cSum] = deriveFusionTables(performance,probePerformance,cfg);

fprintf('\n[5/6] Deriving within-scale information and matched effects...\n');
[wRaw,wSum,weRaw,weSum] = deriveWithinScaleTables(withinScalePerformance,cfg);

fprintf('\n[6/6] Exporting manuscript sections...\n');
if ~isfolder(cfg.withinOutputDir), mkdir(cfg.withinOutputDir); end
writetable(wRaw,fullfile(cfg.withinOutputDir,'within_scale_metrics_by_run.csv'));
% Figure 3 reports positive-class F1 only; do not export unused endpoints.
writetable(aRaw(aRaw.Metric=="F1",:),fullfile(cfg.outputDir,'fusion_gain_by_run.csv'));
writetable(bRaw(bRaw.Metric=="F1",:),fullfile(cfg.outputDir,'individual_scale_contribution_by_run.csv'));
writetable(cRaw(cRaw.Metric=="F1",:),fullfile(cfg.outputDir,'shared_scale_specific_contribution_by_run.csv'));


%% ------------------------------------------------------------------------
function T=emptyPerformanceTable()
T=table('Size',[0 13], ...
    'VariableTypes',{'double','string','string','string','double', ...
    'double','double','double','double','double','double','double','double'}, ...
    'VariableNames',{'Run','Model','ConfigCode','Configuration','NumScales', ...
    'F1','BalancedAccuracy','Accuracy','AUC','Kappa','Precision','Recall','Specificity'});
end

function T=emptyProbeTable()
T=table('Size',[0 13], ...
    'VariableTypes',{'double','string','string','string','string', ...
    'double','double','double','double','double','double','double','double'}, ...
    'VariableNames',{'Run','Model','ConfigCode','Configuration','Component', ...
    'F1','BalancedAccuracy','Accuracy','AUC','Kappa','Precision','Recall','Specificity'});
end

function T=emptyWithinScaleTable()
T=table('Size',[0 14], ...
    'VariableTypes',{'double','string','string','string','string','string', ...
    'double','double','double','double','double','double','double','double'}, ...
    'VariableNames',{'Run','SourceModel','ConfigCode','Configuration','Scale','Representation', ...
    'F1','BalancedAccuracy','Accuracy','AUC','Kappa','Precision','Recall','Specificity'});
end

function T=emptyManifestTable()
T=table('Size',[0 9], ...
    'VariableTypes',{'double','string','string','string','string','string','string','string','string'}, ...
    'VariableNames',{'Run','Model','ConfigCode','Configuration','ActiveScales','Status', ...
    'ModelFile','ReusedFor','TrainingKey'});
end

function row=performanceRow(runIndex,modelType,code,configName,numScales,M)
row=table(runIndex,string(modelType),string(code),string(configName),numScales, ...
    M.F1,M.BalancedAccuracy,M.Accuracy,M.AUC,M.Kappa,M.Precision,M.Recall,M.Specificity, ...
    'VariableNames',{'Run','Model','ConfigCode','Configuration','NumScales', ...
    'F1','BalancedAccuracy','Accuracy','AUC','Kappa','Precision','Recall','Specificity'});
end

function tf=hasPerformance(P,r,m,c)
tf=any(P.Run==r & P.Model==string(m) & P.ConfigCode==string(c));
end

function tf=hasWithinRepresentation(W,r,scale,rep)
tf=any(W.Run==r & W.Scale==string(scale) & W.Representation==string(rep));
end

function n=countProbeRows(P,r,c)
n=sum(P.Run==r & P.ConfigCode==string(c));
end

function P=replaceProbeRows(P,rows,r,c)
P(P.Run==r & P.ConfigCode==string(c),:)=[];
P=[P;rows];
end

function n=countWithinModelRows(W,r,m)
n=sum(W.Run==r & W.SourceModel==string(m));
end

function n=expectedWithinRows(m)
switch string(m)
    case {"SR","SSR"}, n=3;
    case "SSSR", n=9;
    otherwise, n=0;
end
end

function W=replaceWithinModelRows(W,rows,r,m)
W(W.Run==r & W.SourceModel==string(m),:)=[];
W=[W;rows];
end

function T=upsertManifest(T,r,m,c,name,active,status,file,reusedFor)
key="R"+compose('%02d',r)+"_"+string(m)+"_"+string(c);
mask=T.TrainingKey==key;
row=table(r,string(m),string(c),string(name),string(active),string(status), ...
    string(file),string(reusedFor),key, ...
    'VariableNames',T.Properties.VariableNames);
if any(mask), T(mask,:)=row; else, T=[T;row]; end
end

function savePartial(file,P,Q,W,M,cfg)
safeSaveStruct(file,struct('performance',P,'probePerformance',Q, ...
    'withinScalePerformance',W,'trainingManifest',M,'cfg',cfg));
end
