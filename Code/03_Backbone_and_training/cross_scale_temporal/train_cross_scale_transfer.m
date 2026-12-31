%% Cross-scale disease information transfer
% Leakage-safe, hypothesis-driven cross-scale disease classification.
%
% Pairwise transfer (one labelled source -> one target):
%   - SSR source transfer: strict zero-shot CNN-BiLSTM reference.
%   - SR target-adapted: source supervision + unlabelled-target CORAL.
%   - SSSR shared target-adapted: complete source SSSR supervision,
%     shared-target CORAL, and shared-branch target inference.
%
% Leave-one-scale-out (two labelled sources -> held-out third scale):
%   - SSR source ensemble: late fusion of two independent SSR models.
%   - SR pooled: one shared model, no alignment.
%   - SR source-aligned: source-source CORAL.
%   - SR source-and-target-aligned: source-source and source-target CORAL.
%   - SSSR shared transfer: complete SSSR source training and shared inference.
%   - SSSR shared target-adapted: complete SSSR source training, source-target
%     alignment and shared inference.
%
% Evaluation design:
%   1. A single matched-unit assignment is generated per repeat and reused
%      at all scales. Genuine plot/replicate IDs are used when available;
%      otherwise, verified sample-matched IDs are used across the scales.
%   2. Redundant pairwise SR-without-alignment and nominally aligned DG
%      models are removed; SSR is the source-only CNN-BiLSTM reference.
%   3. Pairwise SSSR is evaluated only with target adaptation. Its source
%      training includes shared, private and joint classification heads.
%   4. LOSO SSSR includes a private encoder and private/joint supervision for
%      each source; only its shared path is used for an unseen target.
%   5. Representation similarity compares different scales on matched held-
%      out groups; the scale probe predicts scale, not disease.
%   6. Statistics are limited to prespecified hypothesis contrasts, with
%      Holm correction within metric x hypothesis x protocol families.
%   7. Within-target reference aliases are explicit and transfer retention
%      is calculated repeat-by-repeat whenever run-level references exist.
%   8. Domain-shift exports remain direction- and model-specific.
%
% Required toolboxes:
%   Statistics and Machine Learning Toolbox
%   Deep Learning Toolbox

% Run from the main analysis live script.


rng(42,"twister");

cfg = createTransferConfig();
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataDir = dataset_directory(root);
cfg.leafFile = fullfile(dataDir,"Leaf.mat");
cfg.groundFile = fullfile(dataDir,"GC.mat");
cfg.uavFile = fullfile(dataDir,"UAS.mat");
cfg.outputFolder = fullfile(root,"05_Cross_scale_transfer_Figure2","results","computed");
if ismember(string(getenv("HSI_RESULT_MODE")),["data_check","backbone_check"]), cfg.outputFolder=fullfile(root,"01_Data_and_preprocessing","results","cross_scale"); end
if ~isfolder(cfg.outputFolder), mkdir(cfg.outputFolder); end
fprintf('Running %s\n',cfg.version);
fprintf('Output folder: %s\n',cfg.outputFolder);

experimentTimer = tic;

%% 1. Load, harmonize and validate data
D = loadCrossScaleData(cfg);
writetable(D.qualityReport,fullfile(cfg.outputFolder,"DataQualityReport.csv"));
writematrix(D.wavelengths,fullfile(cfg.outputFolder,"CommonWavelengthGrid.csv"));

%% 2. Create one master group assignment per repeat
splits = createMasterGroupSplits(D,cfg);
[splitAssignments,splitSummary] = splitTables(splits,D,cfg);
writetable(splitAssignments,fullfile(cfg.outputFolder,"MasterGroupAssignments.csv"));
writetable(splitSummary,fullfile(cfg.outputFolder,"SplitSummary.csv"));

if strcmp(getenv("HSI_RESULT_MODE"),"data_check"), return; end
if strcmp(getenv("HSI_RESULT_MODE"),"backbone_check")
    prep=preparePairwiseData(D,splits(1),1,2,cfg);
    enc=buildEncoder(numel(D.wavelengths),cfg,"preflight");
    head=buildHead(cfg.embeddingDim,numel(D.classNames),cfg,"preflight_head");
    [~,scores,z]=predictShared(enc,head,prep.sourceTrain.X(:,:,1:4),D.classNames,cfg);
    assert(all(isfinite(scores),'all') && all(isfinite(z),'all'),'Temporal backbone forward check failed');
    fprintf('Temporal backbone forward check passed.\n'); return;
end

%% 3. Train and evaluate all distinct transfer derivatives
runRows = table;
withinReferenceRows = table;
representationRows = table;
scaleProbeRows = table;
pairs = [1 2;2 1;1 3;3 1;2 3;3 2];

% Cache pairwise SSR scores so LOSO source ensembles use the exact same
% independently trained source models rather than retrained approximations.
ssrCache = cell(cfg.numRepeats,3,3);

for repeat = 1:cfg.numRepeats
    fprintf('\n============================================================\n');
    fprintf('Repeat %d of %d\n',repeat,cfg.numRepeats);
    fprintf('============================================================\n');

    % Matched supervised target references. These are trained on the same
    % master group assignment used by every cross-scale model in this repeat;
    % therefore transfer loss is paired by biological-unit split, not merely
    % by an arbitrary repeat number from a different experiment.
    for scale = 1:3
        withinPrep = prepareWithinTargetData(D,splits(repeat),scale,cfg);
        setModelSeed(cfg,repeat,scale,scale,"WithinTargetSSR");
        withinModel = trainSingleSourceSSR(withinPrep.train,withinPrep.validation,D,cfg);
        [pred,score,~] = predictShared(withinModel.encoder,withinModel.classifier, ...
            withinPrep.test.X,D.classNames,cfg);
        M = binaryMetrics(withinPrep.test.Y,pred,score,D.classNames,D.positiveClass);
        withinReferenceRows = [withinReferenceRows;table(repeat,cfg.scaleNames(scale), ...
            "SSR",M.Accuracy,M.Precision,M.Recall,M.F1Score,M.BalancedAccuracy,M.Kappa,M.AUC, ...
            'VariableNames',["Repeat","Scale","Model","Accuracy","Precision","Recall", ...
            "F1Score","BalancedAccuracy","Kappa","AUC"])]; %#ok<AGROW>
    end

    %% 3A. Pairwise transfer
    for p = 1:size(pairs,1)
        source = pairs(p,1);
        target = pairs(p,2);
        direction = cfg.scaleNames(source) + " -> " + cfg.scaleNames(target);
        fprintf('\nPairwise: %s\n',direction);

        prep = preparePairwiseData(D,splits(repeat),source,target,cfg);

        % SSR source transfer: the unique source-only CNN-BiLSTM reference.
        % SR target-adapted uses the same seed and architecture so the
        % prespecified contrast primarily isolates target alignment.
        sharedSeedTag = "PairwiseSharedFamily";
        setModelSeed(cfg,repeat,source,target,sharedSeedTag);
        ssr = trainSingleSourceSSR(prep.sourceTrain,prep.sourceValidation,D,cfg);
        [pred,score,embTarget] = predictShared(ssr.encoder,ssr.classifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"Pairwise","DomainGeneralization", ...
            source,target,"SSR source transfer","H2",M,prep,cfg);
        ssrCache{repeat,source,target} = struct('score',score,'pred',pred, ...
            'encoder',ssr.encoder,'classifier',ssr.classifier, ...
            'normalization',prep.normalization);


        % SR target-adapted: source labels + target-training spectra without
        % target labels. The held-out target test partition is untouched.
        setModelSeed(cfg,repeat,source,target,sharedSeedTag);
        sr = trainPairwiseSR(prep,D,cfg);
        [pred,score,~] = predictShared(sr.encoder,sr.classifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"Pairwise", ...
            "UnsupervisedDomainAdaptation",source,target, ...
            "SR target-adapted","H1",M,prep,cfg);

        % Complete source SSSR: shared/private/joint heads are all supervised.
        % Only the shared encoder and shared classifier transfer to target.
        setModelSeed(cfg,repeat,source,target,"PairwiseSSSRFamily");
        sssr = trainPairwiseSSSR(prep,D,cfg);
        [pred,score,~] = predictShared(sssr.sharedEncoder,sssr.sharedClassifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"Pairwise", ...
            "UnsupervisedDomainAdaptation",source,target, ...
            "SSSR shared target-adapted","H3",M,prep,cfg);
    end

    %% 3B. Leave-one-scale-out transfer
    for target = 1:3
        sources = setdiff(1:3,target,'stable');
        fprintf('\nLOSO: %s + %s -> %s\n',cfg.scaleNames(sources(1)), ...
            cfg.scaleNames(sources(2)),cfg.scaleNames(target));
        prep = prepareLOSOData(D,splits(repeat),sources,target,cfg);

        % SSR source ensemble: average probabilities from the two cached,
        % independently trained source-specific models.
        score1 = ssrCache{repeat,sources(1),target}.score;
        score2 = ssrCache{repeat,sources(2),target}.score;
        score = (score1+score2)/2;
        [~,idx] = max(score,[],2);
        pred = categorical(D.classNames(idx),D.classNames);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"LOSO","DomainGeneralization", ...
            sources,target,"SSR source ensemble","H2",M,prep,cfg);

        % SR family uses identical initialization and batch seed for the
        % pooled, source-aligned and source-and-target-aligned derivatives.
        setModelSeed(cfg,repeat,sum(sources),target,"LOSOSRFamily");
        srPooled = trainLOSOSR(prep,D,cfg,false,false);
        [pred,score,~] = predictShared(srPooled.encoder,srPooled.classifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"LOSO","DomainGeneralization", ...
            sources,target,"SR pooled","H1",M,prep,cfg);

        setModelSeed(cfg,repeat,sum(sources),target,"LOSOSRFamily");
        srSource = trainLOSOSR(prep,D,cfg,true,false);
        [pred,score,~] = predictShared(srSource.encoder,srSource.classifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"LOSO","DomainGeneralization", ...
            sources,target,"SR source-aligned","H1",M,prep,cfg);

        setModelSeed(cfg,repeat,sum(sources),target,"LOSOSRFamily");
        srTarget = trainLOSOSR(prep,D,cfg,true,true);
        [pred,score,~] = predictShared(srTarget.encoder,srTarget.classifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"LOSO", ...
            "UnsupervisedDomainAdaptation",sources,target, ...
            "SR source-and-target-aligned","H1",M,prep,cfg);

        % Complete two-source SSSR under DG and UDA. Both variants supervise
        % shared, private and joint outputs for each labelled source.
        setModelSeed(cfg,repeat,sum(sources),target,"LOSOSSSRFamily");
        sssrDG = trainLOSOSSSR(prep,D,cfg,false);
        [pred,score,~] = predictShared(sssrDG.sharedEncoder,sssrDG.sharedClassifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"LOSO","DomainGeneralization", ...
            sources,target,"SSSR shared transfer","H3",M,prep,cfg);

        setModelSeed(cfg,repeat,sum(sources),target,"LOSOSSSRFamily");
        sssrUDA = trainLOSOSSSR(prep,D,cfg,true);
        [pred,score,~] = predictShared(sssrUDA.sharedEncoder,sssrUDA.sharedClassifier, ...
            prep.targetTest.X,D.classNames,cfg);
        M = binaryMetrics(prep.targetTest.Y,pred,score,D.classNames,D.positiveClass);
        runRows = addRunRow(runRows,repeat,"LOSO", ...
            "UnsupervisedDomainAdaptation",sources,target, ...
            "SSSR shared target-adapted","H3",M,prep,cfg);
    end

    % Repeat-level checkpoint protects long runs from interruption.
    writetable(runRows,fullfile(cfg.outputFolder,"CrossScale_RunLevelResults_CHECKPOINT.csv"));
    writetable(withinReferenceRows,fullfile(cfg.outputFolder,"MatchedWithinTarget_SSR_References_CHECKPOINT.csv"));
    save(fullfile(cfg.outputFolder,"TransferCheckpoint.mat"),"cfg","splits","runRows", ...
        "withinReferenceRows","representationRows","scaleProbeRows","repeat","-v7.3");
end

writetable(runRows(:,["Repeat","Protocol","TransferSetting","TrainScale","TestScale","Direction","Model","F1Score"]),fullfile(cfg.outputFolder,"cross_scale_F1_by_repeat.csv"));
writetable(withinReferenceRows(:,["Repeat","Scale","Model","F1Score"]),fullfile(cfg.outputFolder,"within_target_F1_by_repeat.csv"));

%% 4. Summaries, prespecified inference and transfer retention
summaryNumeric = summarizeRuns(runRows);

[pairedComparisons,pairedDifferences] = prespecifiedComparisons(runRows,cfg);
[referenceMap,withinRows] = matchedWithinScaleReferences(withinReferenceRows);
transferRetention = calculateTransferRetention(runRows,withinRows,referenceMap,cfg);

[h2Comparisons,h2Differences] = transferLossComparisons(transferRetention,cfg);
if ~isempty(h2Comparisons),pairedComparisons = [pairedComparisons;h2Comparisons];end
if ~isempty(h2Differences),pairedDifferences = [pairedDifferences;h2Differences];end


%% 5. Figure- and table-ready exports
exports = buildPublicationExports(runRows,summaryNumeric,pairedComparisons, ...
    pairedDifferences,transferRetention,cfg);

exports.mainA.RetentionRatioOfMeansPercent = 100*exports.mainA.CrossScaleF1Mean./exports.mainA.WithinTargetF1Mean;
writetable(exports.mainA,fullfile(cfg.outputFolder,"Figure2a_transfer_retention.csv"));
writetable(exports.mainB,fullfile(cfg.outputFolder,"Figure2b_pairwise_effects.csv"));
writetable(exports.mainC(:,["TrainScale","TestScale","Direction","Model","N","F1ScoreMean","F1ScoreSD","F1ScoreCILow","F1ScoreCIHigh"]),fullfile(cfg.outputFolder,"Figure2c_LOSO_generalization.csv"));
writetable(exports.mainD,fullfile(cfg.outputFolder,"Figure2d_LOSO_effects.csv"));

% The four manuscript panels are prepared by run_analysis_section; no unused supplementary figures.

% Remove transient checkpoints only after successful completion.
for name=["CrossScale_RunLevelResults_CHECKPOINT.csv","MatchedWithinTarget_SSR_References_CHECKPOINT.csv","TransferCheckpoint.mat"]
    p=fullfile(cfg.outputFolder,name); if isfile(p), delete(p); end
end

elapsed = toc(experimentTimer);
fprintf('\nCross-scale transfer completed in %.2f minutes.\n',elapsed/60);
fprintf('Results saved in %s\n',cfg.outputFolder);

%% ========================================================================
% CONFIGURATION
% =========================================================================
function cfg = createTransferConfig()
cfg.version = "Cross-scale transfer analysis";
cfg.leafFile   = "Data_Leaf_TwoClasses2.mat";
cfg.groundFile = "Data_Ground_Canopy_TwoClasses2.mat";
cfg.uavFile    = "Data_UAV_Canopy_TwoClasses2.mat";
cfg.scaleNames = ["Leaf","GC","UAS"];
cfg.scaleCodes = ["L","G","U"];
cfg.fallbackRanges = [350 2500;350 2500;400 2500];
cfg.commonGridStepNm = 5;
cfg.removeRangesNm = zeros(0,2);
cfg.excludeFirstDateWhenSix = true;

cfg.numRepeats = 10;
cfg.validationFraction = 0.20;
cfg.testFraction = 0.20;
cfg.randomSeed = 42;
cfg.strictGroupSplitting = true;
cfg.maxSplitAttempts = 200;

cfg.numFilters1 = 32;
cfg.numFilters2 = 64;
cfg.filterSize1 = 3;
cfg.filterSize2 = 3;
cfg.biLSTMUnits = 128;
cfg.embeddingDim = 64;
cfg.dropout = 0.30;
cfg.maxEpochs = 100;
cfg.miniBatchSize = 32;
cfg.learningRate = 1e-3;
cfg.gradientDecay = 0.9;
cfg.squaredGradientDecay = 0.999;
cfg.learnRateDropPeriod = 25;
cfg.learnRateDropFactor = 0.5;
cfg.validationPatience = 15;
cfg.verboseEpochs = true;

cfg.lambdaAlign = 0.20;
cfg.lambdaOrth = 0.05;
cfg.alignmentMethod = "CORAL";
cfg.alpha = 0.05;

cfg.outputFolder = "CrossScaleTransferResults";
cfg.figureResolution = 600;
end

%% ========================================================================
% DATA LOADING AND MASTER SPLITTING
% =========================================================================
function D = loadCrossScaleData(cfg)
files = [cfg.leafFile,cfg.groundFile,cfg.uavFile];
dataVars = ["Leaf_Data","Ground_Canopy_Data","UAV_Canopy_Data"];
labelVars = ["Leaf_Labels","Ground_Canopy_Labels","UAV_Canopy_Labels"];
waveVars = ["Leaf_Wavelengths","Ground_Canopy_Wavelengths","UAV_Canopy_Wavelengths"];
raw = cell(1,3);

for s = 1:3
    assert(isfile(files(s)),'Required file not found: %s',files(s));
    A = load(files(s));
    assert(isfield(A,dataVars(s)) && isfield(A,labelVars(s)), ...
        'Required variables are missing from %s.',files(s));
    M = double(A.(dataVars(s)));
    % Each categorical label represents one biological observation. Rows in
    % the spectral matrix are complete observation blocks stacked by date.
    % For example, 1,695 rows / 339 labels = five temporal positions.
    Y = categorical(A.(labelVars(s))(:));
    assert(~isempty(Y),'No labels were found in %s.',files(s));
    if isfield(A,waveVars(s))
        wavelengths = double(A.(waveVars(s))(:));
    else
        wavelengths = linspace(cfg.fallbackRanges(s,1), ...
            cfg.fallbackRanges(s,2),size(M,2))';
        warning('%s lacks %s; fallback wavelength range used.',files(s),waveVars(s));
    end
    assert(numel(wavelengths)==size(M,2),'Wavelength length mismatch in %s.',files(s));
    assert(mod(size(M,1),numel(Y))==0,'Rows are not divisible by labels in %s.',files(s));
    numDates = size(M,1)/numel(Y);
    assert(numDates>=1 && numDates==floor(numDates), ...
        'The number of temporal positions is invalid in %s.',files(s));
    X = permute(reshape(M,[numel(Y),numDates,size(M,2)]),[3 2 1]);
    groups = findGroupVariable(A,numel(Y),cfg,files(s));
    assert(isequal(groups,string(repelem((1:113)',3))), ...
        'Expected staged plot identifiers. Run multiscale_disease_analysis(''check'') first.');
    raw{s} = struct('X',X,'Y',Y,'wavelengths',wavelengths, ...
        'groups',groups,'originalDates',numDates);
end

% Resolve missing IDs jointly. If every file lacks group IDs but the three
% scales are sample-matched, the same synthetic sample ID is assigned at all
% scales and partitioned once. This prevents cross-scale sample leakage but
% cannot protect against multiple samples from one unknown biological unit.
raw = resolveCrossScaleGroupIDs(raw,cfg,files);

% Labels and resolved group identities must refer to the same units.
validateGroupLabelsAcrossScales(raw);

lo = ceil(max(cellfun(@(x)min(x.wavelengths),raw))/cfg.commonGridStepNm)*cfg.commonGridStepNm;
hi = floor(min(cellfun(@(x)max(x.wavelengths),raw))/cfg.commonGridStepNm)*cfg.commonGridStepNm;
w = (lo:cfg.commonGridStepNm:hi)';
for k = 1:size(cfg.removeRangesNm,1)
    w = w(~(w>=cfg.removeRangesNm(k,1) & w<=cfg.removeRangesNm(k,2)));
end

D.scales = cell(1,3);
quality = table;
dateCounts = zeros(3,1);
allLabels = strings(0,1);
for s = 1:3
    [ws,order] = sort(raw{s}.wavelengths);
    X0 = raw{s}.X(order,:,:);
    X = zeros(numel(w),size(X0,2),size(X0,3),'single');
    for n = 1:size(X0,3)
        X(:,:,n) = single(interp1(ws,double(X0(:,:,n)),w,'linear','extrap'));
    end
    firstDateExcluded = false;
    if cfg.excludeFirstDateWhenSix && size(X,2)==6
        X = X(:,2:end,:);
        firstDateExcluded = true;
    end
    X(~isfinite(X)) = NaN;
    for band = 1:size(X,1)
        replacement = median(X(band,:,:),'all','omitnan');
        if ~isfinite(replacement), replacement = 0; end
        z = X(band,:,:);
        z(~isfinite(z)) = replacement;
        X(band,:,:) = z;
    end
    dateCounts(s) = size(X,2);
    D.scales{s} = struct('name',cfg.scaleNames(s),'X',X, ...
        'Y',raw{s}.Y,'group',raw{s}.groups);
    allLabels = [allLabels;string(raw{s}.Y)]; %#ok<AGROW>
    quality = [quality;table(cfg.scaleNames(s),size(X,3),raw{s}.originalDates, ...
        size(X,2),firstDateExcluded,size(X,1),sum(~isfinite(X),'all'), ...
        'VariableNames',["Scale","Samples","OriginalDates","DatesUsed", ...
        "FirstDateExcluded","Bands","NonfiniteAfterCleaning"])]; %#ok<AGROW>
end
assert(numel(unique(dateCounts))==1, ...
    'All scales must have the same number of temporal positions; obtained %s.',mat2str(dateCounts'));
D.wavelengths = w;
D.classNames = unique(allLabels,'stable');
assert(numel(D.classNames)==2,'Exactly two disease classes are required.');
D.positiveClass = inferPositiveClass(D.classNames);
D.qualityReport = quality;
end

function groups = findGroupVariable(A,N,cfg,fileName)
candidates = ["Plot_ID","PlotID","plotID","Replicate_ID","ReplicateID", ...
    "Biological_Replicate_ID","Group_ID","GroupID"];
groups = strings(0,1);
for name = candidates
    if isfield(A,name) && numel(A.(name))==N
        groups = string(A.(name)(:));
        break;
    end
end
if isempty(groups)
    groups = strings(0,1);
    warning('%s contains no usable plot/biological-replicate identifier.',fileName);
end
if ~isempty(groups)
    assert(all(strlength(groups)>0),'Empty group identifiers detected in %s.',fileName);
end
end

function raw = resolveCrossScaleGroupIDs(raw,cfg,files)
hasIDs = cellfun(@(x)~isempty(x.groups),raw);
if all(hasIDs)
    % If all scales provide identifiers, they must describe the same ordered
    % observations whenever sample counts are equal.
    if numel(raw{1}.groups)==numel(raw{2}.groups) && numel(raw{1}.groups)==numel(raw{3}.groups)
        assert(isequal(raw{1}.groups,raw{2}.groups) && isequal(raw{1}.groups,raw{3}.groups), ...
            ['Group identifiers exist in all files but do not match sample-by-sample. ' ...
             'Provide a verified cross-scale ID mapping before running Experiment II.']);
    end
    return;
end

N = cellfun(@(x)numel(x.Y),raw);
assert(numel(unique(N))==1, ...
    ['Group IDs are missing and sample counts differ across scales. A common ' ...
     'sample-level partition cannot be constructed safely.']);
for s=2:3
    assert(isequal(string(raw{1}.Y),string(raw{s}.Y)), ...
        ['Group IDs are missing and labels are not aligned sample-by-sample ' ...
         'between %s and %s.'],files(1),files(s));
end

if any(hasIDs)
    supplied=find(hasIDs);
    reference=raw{supplied(1)}.groups;
    for s=supplied(2:end)
        assert(isequal(reference,raw{s}.groups), ...
            'Available group identifiers disagree across scales.');
    end
    for s=find(~hasIDs)
        raw{s}.groups=reference;
    end
    warning(['Group IDs were absent from one or more files. IDs from the matched ' ...
        'scale were propagated after verifying equal sample counts and identical labels.']);
else
    matchedIDs="MatchedSample_"+compose('%06d',(1:N(1))');
    for s=1:3,raw{s}.groups=matchedIDs;end
    warning(['No plot/biological-replicate IDs were found. The analysis will partition the ' ...
        'same matched sample IDs once across leaf, GC and UAS. This prevents the ' ...
        'same sample from crossing partitions, but biological-replicate leakage ' ...
        'cannot be excluded. Add Plot_ID or Replicate_ID for publication-grade inference.']);
end
end

function validateGroupLabelsAcrossScales(raw)
allGroups = unique(vertcat(raw{1}.groups,raw{2}.groups,raw{3}.groups),'stable');
for g = allGroups'
    labels = strings(0,1);
    for s = 1:3
        idx = raw{s}.groups==g;
        if any(idx), labels = [labels;string(raw{s}.Y(idx))]; end %#ok<AGROW>
    end
    assert(numel(unique(labels))==1, ...
        'Biological group %s has inconsistent disease labels across scales.',g);
end
end

function pos = inferPositiveClass(classNames)
names = lower(strtrim(string(classNames(:))));
tokens = ["diseased","disease","infected","infection","positive", ...
    "unhealthy","symptomatic","rust","stress","stressed","1"];
hit = false(size(names));
for token = tokens, hit = hit|contains(names,token); end
if sum(hit)==1
    pos = classNames(find(hit,1));
else
    pos = classNames(2);
    warning('Positive class could not be inferred; using "%s".',pos);
end
end

function splits = createMasterGroupSplits(D,cfg)
allGroups = unique(vertcat(D.scales{1}.group,D.scales{2}.group,D.scales{3}.group),'stable');
groupLabelText = strings(numel(allGroups),1);
for i = 1:numel(allGroups)
    labels = strings(0,1);
    for s = 1:3
        idx = D.scales{s}.group==allGroups(i);
        if any(idx), labels = [labels;string(D.scales{s}.Y(idx))]; end %#ok<AGROW>
    end
    u = unique(labels);
    assert(numel(u)==1,'Group %s contains inconsistent labels.',allGroups(i));
    groupLabelText(i) = u;
end
groupLabels = categorical(groupLabelText,D.classNames);

splits = repmat(struct, cfg.numRepeats,1);
for repeat = 1:cfg.numRepeats
    accepted = false;
    for attempt = 1:cfg.maxSplitAttempts
        rng(cfg.randomSeed+1000*(repeat-1)+attempt-1,'twister');
        outer = cvpartition(groupLabels,'Holdout',cfg.testFraction);
        remainGroups = allGroups(training(outer));
        remainLabels = groupLabels(training(outer));
        testGroups = allGroups(test(outer));
        relativeValidation = cfg.validationFraction/(1-cfg.testFraction);
        inner = cvpartition(remainLabels,'Holdout',relativeValidation);
        trainGroups = remainGroups(training(inner));
        validationGroups = remainGroups(test(inner));
        if partitionsValidForEveryScale(D,trainGroups,validationGroups,testGroups)
            accepted = true;
            break;
        end
    end
    assert(accepted,'Could not create class-complete master split for repeat %d.',repeat);
    splits(repeat).repeat = repeat;
    splits(repeat).trainGroups = trainGroups;
    splits(repeat).validationGroups = validationGroups;
    splits(repeat).testGroups = testGroups;
    for s = 1:3
        groups = D.scales{s}.group;
        splits(repeat).scale(s).trainIdx = find(ismember(groups,trainGroups));
        splits(repeat).scale(s).validationIdx = find(ismember(groups,validationGroups));
        splits(repeat).scale(s).testIdx = find(ismember(groups,testGroups));
    end
end
end

function ok = partitionsValidForEveryScale(D,tr,va,te)
ok = true;
assert(isempty(intersect(tr,va)) && isempty(intersect(tr,te)) && isempty(intersect(va,te)), ...
    'Master group partitions overlap.');
for s = 1:3
    G = D.scales{s}.group; Y = D.scales{s}.Y;
    sets = {tr,va,te};
    for q = 1:3
        idx = ismember(G,sets{q});
        ok = ok && any(idx) && numel(unique(Y(idx)))==2;
    end
end
end

function [A,S] = splitTables(splits,D,cfg)
A = table; S = table;
for r = 1:numel(splits)
    for part = ["Train","Validation","Test"]
        groups = splits(r).(lower(part)+"Groups");
        labels = strings(numel(groups),1);
        for i = 1:numel(groups)
            for s = 1:3
                idx = find(D.scales{s}.group==groups(i),1);
                if ~isempty(idx), labels(i)=string(D.scales{s}.Y(idx)); break; end
            end
        end
        A = [A;table(repmat(r,numel(groups),1),repmat(part,numel(groups),1), ...
            groups,labels,'VariableNames',["Repeat","Partition","GroupID","Class"])]; %#ok<AGROW>
    end
    for s = 1:3
        z = splits(r).scale(s);
        S = [S;table(r,cfg.scaleNames(s),numel(z.trainIdx), ...
            numel(z.validationIdx),numel(z.testIdx), ...
            'VariableNames',["Repeat","Scale","TrainN","ValidationN","TestN"])]; %#ok<AGROW>
    end
end
end

%% ========================================================================
% DATA PREPARATION
% =========================================================================
function P = preparePairwiseData(D,split,source,target,cfg)
S = D.scales{source}; T = D.scales{target};
a = split.scale(source); b = split.scale(target);
[normalization,standardize] = sourceNormalization(S.X(:,:,a.trainIdx));
P.sourceTrain = makeData(standardize(S.X(:,:,a.trainIdx)),S.Y(a.trainIdx),S.group(a.trainIdx));
P.sourceValidation = makeData(standardize(S.X(:,:,a.validationIdx)),S.Y(a.validationIdx),S.group(a.validationIdx));
P.sourceTest = makeData(standardize(S.X(:,:,a.testIdx)),S.Y(a.testIdx),S.group(a.testIdx));
P.targetUnlabelled = makeData(standardize(T.X(:,:,b.trainIdx)),T.Y(b.trainIdx),T.group(b.trainIdx));
P.targetTest = makeData(standardize(T.X(:,:,b.testIdx)),T.Y(b.testIdx),T.group(b.testIdx));
P.normalization = normalization;
P.SourceScale = cfg.scaleNames(source);
P.TargetScale = cfg.scaleNames(target);
P.TrainN = numel(P.sourceTrain.Y);
P.ValidationN = numel(P.sourceValidation.Y);
P.UnlabelledTargetN = numel(P.targetUnlabelled.Y);
P.TestN = numel(P.targetTest.Y);
end

function P = prepareWithinTargetData(D,split,scale,cfg) %#ok<INUSD>
Q=D.scales{scale};a=split.scale(scale);
[P.normalization,standardize]=sourceNormalization(Q.X(:,:,a.trainIdx));
P.train=makeData(standardize(Q.X(:,:,a.trainIdx)),Q.Y(a.trainIdx),Q.group(a.trainIdx));
P.validation=makeData(standardize(Q.X(:,:,a.validationIdx)),Q.Y(a.validationIdx),Q.group(a.validationIdx));
P.test=makeData(standardize(Q.X(:,:,a.testIdx)),Q.Y(a.testIdx),Q.group(a.testIdx));
end

function P = prepareLOSOData(D,split,sources,target,cfg)
assert(numel(sources)==2,'LOSO requires two source scales.');
allTrain = cat(3,D.scales{sources(1)}.X(:,:,split.scale(sources(1)).trainIdx), ...
    D.scales{sources(2)}.X(:,:,split.scale(sources(2)).trainIdx));
[normalization,standardize] = sourceNormalization(allTrain);
P.sourceTrain = cell(1,2);
P.sourceValidation = cell(1,2);
P.sourceTest = cell(1,2);
for k = 1:2
    s = sources(k); a = split.scale(s); Q = D.scales{s};
    P.sourceTrain{k} = makeData(standardize(Q.X(:,:,a.trainIdx)),Q.Y(a.trainIdx),Q.group(a.trainIdx));
    P.sourceValidation{k} = makeData(standardize(Q.X(:,:,a.validationIdx)),Q.Y(a.validationIdx),Q.group(a.validationIdx));
    P.sourceTest{k} = makeData(standardize(Q.X(:,:,a.testIdx)),Q.Y(a.testIdx),Q.group(a.testIdx));
end
b = split.scale(target); T = D.scales{target};
P.targetUnlabelled = makeData(standardize(T.X(:,:,b.trainIdx)),T.Y(b.trainIdx),T.group(b.trainIdx));
P.targetTest = makeData(standardize(T.X(:,:,b.testIdx)),T.Y(b.testIdx),T.group(b.testIdx));
P.normalization = normalization;
P.SourceScale = strjoin(cfg.scaleNames(sources),"+");
P.TargetScale = cfg.scaleNames(target);
P.TrainN = sum(cellfun(@(x)numel(x.Y),P.sourceTrain));
P.ValidationN = sum(cellfun(@(x)numel(x.Y),P.sourceValidation));
P.UnlabelledTargetN = numel(P.targetUnlabelled.Y);
P.TestN = numel(P.targetTest.Y);
end

function [info,f] = sourceNormalization(X)
mu = mean(X,[2 3],'omitnan');
sd = std(X,0,[2 3],'omitnan');
sd(sd<1e-8 | ~isfinite(sd)) = 1;
info = struct('mean',single(mu),'std',single(sd));
f = @(Z)(single(Z)-info.mean)./info.std;
end

function D = makeData(X,Y,group)
D = struct('X',single(X),'Y',categorical(Y(:)),'group',string(group(:)));
end

function setModelSeed(cfg,repeat,source,target,family)
code = sum(double(char(family)).*(1:numel(char(family))));
rng(cfg.randomSeed + repeat*100000 + source*1000 + target*100 + mod(code,97),'twister');
end

%% ========================================================================
% CONVENTIONAL AND CNN REFERENCES
% =========================================================================
function encoder = buildEncoder(numBands,cfg,prefix)
prefix = char(string(prefix));
encoder = dlnetwork([
    sequenceInputLayer(numBands,Normalization='none',Name=[prefix '_input'])
    convolution1dLayer(cfg.filterSize1,cfg.numFilters1,Padding='same',Name=[prefix '_conv1'])
    batchNormalizationLayer(Name=[prefix '_bn1'])
    reluLayer(Name=[prefix '_relu1'])
    convolution1dLayer(cfg.filterSize2,cfg.numFilters2,Padding='same',Name=[prefix '_conv2'])
    batchNormalizationLayer(Name=[prefix '_bn2'])
    reluLayer(Name=[prefix '_relu2'])
    bilstmLayer(cfg.biLSTMUnits,OutputMode='last',Name=[prefix '_bilstm'])
    dropoutLayer(cfg.dropout,Name=[prefix '_dropout'])
    fullyConnectedLayer(cfg.embeddingDim,Name=[prefix '_embedding'])
    reluLayer(Name=[prefix '_embedding_relu'])]);
% Every observation is an independent complete time series. Recurrent
% hidden states must therefore never carry from one mini-batch to another.
encoder = resetState(encoder);
end

function head = buildHead(inputDim,numClasses,cfg,prefix)
prefix = char(string(prefix));
head = dlnetwork([
    featureInputLayer(inputDim,Normalization='none',Name=[prefix '_input'])
    fullyConnectedLayer(64,Name=[prefix '_fc'])
    reluLayer(Name=[prefix '_relu'])
    dropoutLayer(cfg.dropout,Name=[prefix '_dropout'])
    fullyConnectedLayer(numClasses,Name=[prefix '_logits'])]);
end

function target = oneHotTargets(Y,classNames)
y = onehotencode(Y(:),2,'ClassNames',classNames);
target = dlarray(single(y'),'CB');
end

function L = crossEntropyLoss(logits,target)
p = softmax(logits);
assert(isequal(size(p),size(target)), ...
    'Cross-entropy size mismatch: prediction %s, target %s.', ...
    mat2str(size(p)),mat2str(size(target)));
L = -mean(sum(target.*log(p+1e-8),1));
end

function n = labelledBatchSize(X)
% Never assume a physical dimension number for formatted dlarray data.
% MATLAB can arrange labelled dimensions in canonical order.
b=finddim(X,'B');
assert(~isempty(b),'A labelled batch (B) dimension is required.');
n=size(X,b);
end

function Z = concatenateBatches(varargin)
b=finddim(varargin{1},'B');
assert(~isempty(b),'A labelled batch (B) dimension is required.');
Z=cat(b,varargin{:});
end

function Z = selectBatchObservations(Z,indices)
b=finddim(Z,'B');
assert(~isempty(b),'A labelled batch (B) dimension is required.');
subs=repmat({':'},1,max(ndims(Z),b));
subs{b}=indices;
Z=Z(subs{:});
end

function L = orthogonalityLoss(shared,private)
cosine = sum(shared.*private,1)./(sqrt(sum(shared.^2,1)+1e-8).*sqrt(sum(private.^2,1)+1e-8));
L = mean(cosine.^2,'all');
end

function L = coralLoss(X,Y)
X = unformattedCB(X); Y = unformattedCB(Y);
X = X-mean(X,2); Y = Y-mean(Y,2);
Cx = (X*permute(X,[2 1]))/max(size(X,2)-1,1);
Cy = (Y*permute(Y,[2 1]))/max(size(Y,2)-1,1);
d = size(X,1);
L = sum((Cx-Cy).^2,'all')/(4*d*d);
end

function X = unformattedCB(X)
c = finddim(X,'C'); b = finddim(X,'B');
assert(~isempty(c)&&~isempty(b),'Expected C and B dimensions.');
raw = stripdims(X);
raw = permute(raw,[c b setdiff(1:ndims(raw),[c b],'stable')]);
X = reshape(raw,size(raw,1),size(raw,2));
end

function lr = epochLearningRate(epoch,cfg)
lr = cfg.learningRate*cfg.learnRateDropFactor^floor((epoch-1)/cfg.learnRateDropPeriod);
end

function value = scalarValue(x)
value = double(gather(extractdata(x)));
end

function net = acceptStateThenResetRecurrent(net,newState)
% Retain state updates produced during forward propagation (including the
% running statistics of batch-normalization layers), then clear BiLSTM
% hidden and cell states before the next independent mini-batch. Without
% this reset, the stored recurrent state has the preceding batch size and
% MATLAB fails when the following batch contains a different number of
% observations.
net.State = newState;
net = resetState(net);
end

function [pred,score,embedding] = predictShared(encoder,classifier,X,classNames,cfg)
N = size(X,3);
score = zeros(N,numel(classNames),'single');
embedding = zeros(N,cfg.embeddingDim,'single');
for first = 1:cfg.miniBatchSize:N
    idx = first:min(first+cfg.miniBatchSize-1,N);
    xb = dlarray(single(X(:,:,idx)),'CTB');
    z = predict(encoder,xb);
    p = softmax(predict(classifier,z));
    embedding(idx,:) = gather(extractdata(z))';
    score(idx,:) = gather(extractdata(p))';
end
[~,m] = max(score,[],2);
pred = categorical(classNames(m),classNames);
end

%% ========================================================================
% SSR AND PAIRWISE SR
% =========================================================================
function model = trainSingleSourceSSR(tr,val,D,cfg)
model.encoder = buildEncoder(size(tr.X,1),cfg,'ssr');
model.classifier = buildHead(cfg.embeddingDim,numel(D.classNames),cfg,'ssr_head');
model = trainPairwiseShared(model,tr,val,[],D,cfg,false);
end

function model = trainPairwiseSR(P,D,cfg)
model.encoder = buildEncoder(size(P.sourceTrain.X,1),cfg,'sr');
model.classifier = buildHead(cfg.embeddingDim,numel(D.classNames),cfg,'sr_head');
model = trainPairwiseShared(model,P.sourceTrain,P.sourceValidation, ...
    P.targetUnlabelled.X,D,cfg,true);
end

function model = trainPairwiseShared(model,tr,val,targetX,D,cfg,useAlignment)
avgE=[];avgSqE=[];avgH=[];avgSqH=[];iteration=0;
best=model;bestLoss=inf;bad=0;N=numel(tr.Y);
for epoch = 1:cfg.maxEpochs
    order = randperm(N);
    for first = 1:cfg.miniBatchSize:N
        iteration=iteration+1;
        idx=order(first:min(first+cfg.miniBatchSize-1,N));
        xb=dlarray(single(tr.X(:,:,idx)),'CTB');
        tb=oneHotTargets(tr.Y(idx),D.classNames);
        xt=[];
        if useAlignment
            j=randi(size(targetX,3),1,numel(idx));
            xt=dlarray(single(targetX(:,:,j)),'CTB');
        end
        [loss,gE,gH,stateE]=dlfeval(@pairwiseSharedGradients,model,xb,tb,xt,cfg,useAlignment);
        rate=epochLearningRate(epoch,cfg);
        [model.encoder,avgE,avgSqE]=adamupdate(model.encoder,gE,avgE,avgSqE,iteration,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
        model.encoder=acceptStateThenResetRecurrent(model.encoder,stateE);
        [model.classifier,avgH,avgSqH]=adamupdate(model.classifier,gH,avgH,avgSqH,iteration,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
    end
    valLoss=sharedValidationLoss(model.encoder,model.classifier,val,D,cfg);
    if cfg.verboseEpochs, fprintf('  shared epoch %03d | val %.4f\n',epoch,valLoss); end
    if valLoss<bestLoss-1e-5, bestLoss=valLoss;best=model;bad=0; else, bad=bad+1; end
    if bad>=cfg.validationPatience, break; end
end
model=best;
end

function [loss,gE,gH,stateE]=pairwiseSharedGradients(model,X,T,Xt,cfg,useAlignment)
sourceBatch=labelledBatchSize(X);
if useAlignment
    [zAll,stateE]=forward(model.encoder,concatenateBatches(X,Xt));
    z=selectBatchObservations(zAll,1:sourceBatch);
    zt=selectBatchObservations(zAll,sourceBatch+1:labelledBatchSize(zAll));
else
    [z,stateE]=forward(model.encoder,X);
end
loss=crossEntropyLoss(forward(model.classifier,z),T);
if useAlignment
    loss=loss+cfg.lambdaAlign*coralLoss(z,zt);
end
[gE,gH]=dlgradient(loss,model.encoder.Learnables,model.classifier.Learnables);
end

function loss=sharedValidationLoss(encoder,classifier,V,D,cfg)
N=numel(V.Y);total=0;
for first=1:cfg.miniBatchSize:N
    idx=first:min(first+cfg.miniBatchSize-1,N);
    z=predict(encoder,dlarray(single(V.X(:,:,idx)),'CTB'));
    t=oneHotTargets(V.Y(idx),D.classNames);
    batch=crossEntropyLoss(predict(classifier,z),t);
    total=total+scalarValue(batch)*numel(idx);
end
loss=total/N;
end

%% ========================================================================
% COMPLETE PAIRWISE SSSR
% =========================================================================
function model=trainPairwiseSSSR(P,D,cfg)
model.sharedEncoder=buildEncoder(size(P.sourceTrain.X,1),cfg,'sssr_shared');
model.privateEncoder=buildEncoder(size(P.sourceTrain.X,1),cfg,'sssr_private');
model.sharedClassifier=buildHead(cfg.embeddingDim,numel(D.classNames),cfg,'sssr_shared_head');
model.privateClassifier=buildHead(cfg.embeddingDim,numel(D.classNames),cfg,'sssr_private_head');
model.jointClassifier=buildHead(2*cfg.embeddingDim,numel(D.classNames),cfg,'sssr_joint_head');

avg=emptyPairSSSRState();avgSq=emptyPairSSSRState();iteration=0;
best=model;bestLoss=inf;bad=0;N=numel(P.sourceTrain.Y);
for epoch=1:cfg.maxEpochs
    order=randperm(N);
    for first=1:cfg.miniBatchSize:N
        iteration=iteration+1;
        idx=order(first:min(first+cfg.miniBatchSize-1,N));
        X=dlarray(single(P.sourceTrain.X(:,:,idx)),'CTB');
        T=oneHotTargets(P.sourceTrain.Y(idx),D.classNames);
        j=randi(size(P.targetUnlabelled.X,3),1,numel(idx));
        Xt=dlarray(single(P.targetUnlabelled.X(:,:,j)),'CTB');
        [loss,G,stateShared,statePrivate]=dlfeval(@pairSSSRGradients,model,X,T,Xt,cfg);
        [model,avg,avgSq]=updatePairSSSR(model,G,avg,avgSq,iteration,epoch,cfg);
        model.sharedEncoder=acceptStateThenResetRecurrent(model.sharedEncoder,stateShared);
        model.privateEncoder=acceptStateThenResetRecurrent(model.privateEncoder,statePrivate);
    end
    valLoss=sharedValidationLoss(model.sharedEncoder,model.sharedClassifier,P.sourceValidation,D,cfg);
    if cfg.verboseEpochs, fprintf('  pair SSSR epoch %03d | val %.4f\n',epoch,valLoss); end
    if valLoss<bestLoss-1e-5,bestLoss=valLoss;best=model;bad=0;else,bad=bad+1;end
    if bad>=cfg.validationPatience,break;end
end
model=best;
end

function [loss,G,stateShared,statePrivate]=pairSSSRGradients(model,X,T,Xt,cfg)
n=labelledBatchSize(X);
[zsAll,stateShared]=forward(model.sharedEncoder,concatenateBatches(X,Xt));
zs=selectBatchObservations(zsAll,1:n);
zt=selectBatchObservations(zsAll,n+1:labelledBatchSize(zsAll));
[zp,statePrivate]=forward(model.privateEncoder,X);
Ls=crossEntropyLoss(forward(model.sharedClassifier,zs),T);
Lp=crossEntropyLoss(forward(model.privateClassifier,zp),T);
Lj=crossEntropyLoss(forward(model.jointClassifier,cat(1,zs,zp)),T);
loss=(Ls+Lp+Lj)/3 + cfg.lambdaAlign*coralLoss(zs,zt) + ...
    cfg.lambdaOrth*orthogonalityLoss(zs,zp);
args={model.sharedEncoder.Learnables,model.privateEncoder.Learnables, ...
    model.sharedClassifier.Learnables,model.privateClassifier.Learnables, ...
    model.jointClassifier.Learnables};
G=cell(size(args));[G{:}]=dlgradient(loss,args{:});
end

function S=emptyPairSSSRState()
S=struct('sharedEncoder',[],'privateEncoder',[],'sharedClassifier',[], ...
    'privateClassifier',[],'jointClassifier',[]);
end

function [model,A,B]=updatePairSSSR(model,G,A,B,it,epoch,cfg)
rate=epochLearningRate(epoch,cfg);
[model.sharedEncoder,A.sharedEncoder,B.sharedEncoder]=adamupdate(model.sharedEncoder,G{1},A.sharedEncoder,B.sharedEncoder,it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
[model.privateEncoder,A.privateEncoder,B.privateEncoder]=adamupdate(model.privateEncoder,G{2},A.privateEncoder,B.privateEncoder,it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
[model.sharedClassifier,A.sharedClassifier,B.sharedClassifier]=adamupdate(model.sharedClassifier,G{3},A.sharedClassifier,B.sharedClassifier,it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
[model.privateClassifier,A.privateClassifier,B.privateClassifier]=adamupdate(model.privateClassifier,G{4},A.privateClassifier,B.privateClassifier,it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
[model.jointClassifier,A.jointClassifier,B.jointClassifier]=adamupdate(model.jointClassifier,G{5},A.jointClassifier,B.jointClassifier,it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
end

%% ========================================================================
% LOSO SR
% =========================================================================
function model=trainLOSOSR(P,D,cfg,alignSources,alignTarget)
model.encoder=buildEncoder(size(P.sourceTrain{1}.X,1),cfg,'loso_sr');
model.classifier=buildHead(cfg.embeddingDim,numel(D.classNames),cfg,'loso_sr_head');
avgE=[];avgSqE=[];avgH=[];avgSqH=[];iteration=0;
best=model;bestLoss=inf;bad=0;
steps=max(cellfun(@(x)ceil(numel(x.Y)/cfg.miniBatchSize),P.sourceTrain));
for epoch=1:cfg.maxEpochs
    for step=1:steps
        iteration=iteration+1;
        n=cfg.miniBatchSize;
        i1=randi(numel(P.sourceTrain{1}.Y),1,n);
        i2=randi(numel(P.sourceTrain{2}.Y),1,n);
        X1=dlarray(single(P.sourceTrain{1}.X(:,:,i1)),'CTB');
        X2=dlarray(single(P.sourceTrain{2}.X(:,:,i2)),'CTB');
        T1=oneHotTargets(P.sourceTrain{1}.Y(i1),D.classNames);
        T2=oneHotTargets(P.sourceTrain{2}.Y(i2),D.classNames);
        Xt=[];
        if alignTarget
            it=randi(size(P.targetUnlabelled.X,3),1,n);
            Xt=dlarray(single(P.targetUnlabelled.X(:,:,it)),'CTB');
        end
        [loss,gE,gH,stateE]=dlfeval(@losoSRGradients,model,X1,T1,X2,T2,Xt,cfg,alignSources,alignTarget);
        rate=epochLearningRate(epoch,cfg);
        [model.encoder,avgE,avgSqE]=adamupdate(model.encoder,gE,avgE,avgSqE,iteration,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
        model.encoder=acceptStateThenResetRecurrent(model.encoder,stateE);
        [model.classifier,avgH,avgSqH]=adamupdate(model.classifier,gH,avgH,avgSqH,iteration,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
    end
    valLoss=losoSharedValidation(model,P.sourceValidation,D,cfg);
    if cfg.verboseEpochs,fprintf('  LOSO SR epoch %03d | val %.4f\n',epoch,valLoss);end
    if valLoss<bestLoss-1e-5,bestLoss=valLoss;best=model;bad=0;else,bad=bad+1;end
    if bad>=cfg.validationPatience,break;end
end
model=best;
end

function [loss,gE,gH,stateE]=losoSRGradients(model,X1,T1,X2,T2,Xt,cfg,alignSources,alignTarget)
n=labelledBatchSize(X1);
if alignTarget
    [zAll,stateE]=forward(model.encoder,concatenateBatches(X1,X2,Xt));
    z1=selectBatchObservations(zAll,1:n);
    z2=selectBatchObservations(zAll,n+1:2*n);
    zt=selectBatchObservations(zAll,2*n+1:labelledBatchSize(zAll));
else
    [zAll,stateE]=forward(model.encoder,concatenateBatches(X1,X2));
    z1=selectBatchObservations(zAll,1:n);
    z2=selectBatchObservations(zAll,n+1:labelledBatchSize(zAll));
end
loss=(crossEntropyLoss(forward(model.classifier,z1),T1)+ ...
    crossEntropyLoss(forward(model.classifier,z2),T2))/2;
alignment=dlarray(single(0));terms=0;
if alignSources,alignment=alignment+coralLoss(z1,z2);terms=terms+1;end
if alignTarget
    alignment=alignment+coralLoss(z1,zt)+coralLoss(z2,zt);terms=terms+2;
end
if terms>0,loss=loss+cfg.lambdaAlign*alignment/terms;end
[gE,gH]=dlgradient(loss,model.encoder.Learnables,model.classifier.Learnables);
end

function loss=losoSharedValidation(model,V,D,cfg)
loss=(sharedValidationLoss(model.encoder,model.classifier,V{1},D,cfg)+ ...
    sharedValidationLoss(model.encoder,model.classifier,V{2},D,cfg))/2;
end

%% ========================================================================
% COMPLETE LOSO SSSR
% =========================================================================
function model=trainLOSOSSSR(P,D,cfg,alignTarget)
model.sharedEncoder=buildEncoder(size(P.sourceTrain{1}.X,1),cfg,'loso_sssr_shared');
for k=1:2
    model.privateEncoder{k}=buildEncoder(size(P.sourceTrain{k}.X,1),cfg,"loso_sssr_private_"+k);
    model.privateClassifier{k}=buildHead(cfg.embeddingDim,numel(D.classNames),cfg,"loso_sssr_private_head_"+k);
    model.jointClassifier{k}=buildHead(2*cfg.embeddingDim,numel(D.classNames),cfg,"loso_sssr_joint_head_"+k);
end
model.sharedClassifier=buildHead(cfg.embeddingDim,numel(D.classNames),cfg,'loso_sssr_shared_head');
avg=emptyLOSOSSSRState();avgSq=emptyLOSOSSSRState();iteration=0;
best=model;bestLoss=inf;bad=0;
steps=max(cellfun(@(x)ceil(numel(x.Y)/cfg.miniBatchSize),P.sourceTrain));
for epoch=1:cfg.maxEpochs
    for step=1:steps
        iteration=iteration+1;n=cfg.miniBatchSize;
        i1=randi(numel(P.sourceTrain{1}.Y),1,n);i2=randi(numel(P.sourceTrain{2}.Y),1,n);
        X1=dlarray(single(P.sourceTrain{1}.X(:,:,i1)),'CTB');
        X2=dlarray(single(P.sourceTrain{2}.X(:,:,i2)),'CTB');
        T1=oneHotTargets(P.sourceTrain{1}.Y(i1),D.classNames);
        T2=oneHotTargets(P.sourceTrain{2}.Y(i2),D.classNames);
        Xt=[];
        if alignTarget
            it=randi(size(P.targetUnlabelled.X,3),1,n);
            Xt=dlarray(single(P.targetUnlabelled.X(:,:,it)),'CTB');
        end
        [loss,G,stateShared,statePrivate1,statePrivate2]=dlfeval(@losoSSSRGradients,model,X1,T1,X2,T2,Xt,cfg,alignTarget);
        [model,avg,avgSq]=updateLOSOSSSR(model,G,avg,avgSq,iteration,epoch,cfg);
        model.sharedEncoder=acceptStateThenResetRecurrent(model.sharedEncoder,stateShared);
        model.privateEncoder{1}=acceptStateThenResetRecurrent(model.privateEncoder{1},statePrivate1);
        model.privateEncoder{2}=acceptStateThenResetRecurrent(model.privateEncoder{2},statePrivate2);
    end
    valModel=struct('encoder',model.sharedEncoder,'classifier',model.sharedClassifier);
    valLoss=losoSharedValidation(valModel,P.sourceValidation,D,cfg);
    if cfg.verboseEpochs,fprintf('  LOSO SSSR epoch %03d | val %.4f\n',epoch,valLoss);end
    if valLoss<bestLoss-1e-5,bestLoss=valLoss;best=model;bad=0;else,bad=bad+1;end
    if bad>=cfg.validationPatience,break;end
end
model=best;
end

function [loss,G,stateShared,statePrivate1,statePrivate2]=losoSSSRGradients(model,X1,T1,X2,T2,Xt,cfg,alignTarget)
n=labelledBatchSize(X1);
if alignTarget
    [zsAll,stateShared]=forward(model.sharedEncoder,concatenateBatches(X1,X2,Xt));
    zs1=selectBatchObservations(zsAll,1:n);
    zs2=selectBatchObservations(zsAll,n+1:2*n);
    zt=selectBatchObservations(zsAll,2*n+1:labelledBatchSize(zsAll));
else
    [zsAll,stateShared]=forward(model.sharedEncoder,concatenateBatches(X1,X2));
    zs1=selectBatchObservations(zsAll,1:n);
    zs2=selectBatchObservations(zsAll,n+1:labelledBatchSize(zsAll));
end
[zp1,statePrivate1]=forward(model.privateEncoder{1},X1);
[zp2,statePrivate2]=forward(model.privateEncoder{2},X2);
classLoss=( ...
    crossEntropyLoss(forward(model.sharedClassifier,zs1),T1)+ ...
    crossEntropyLoss(forward(model.privateClassifier{1},zp1),T1)+ ...
    crossEntropyLoss(forward(model.jointClassifier{1},cat(1,zs1,zp1)),T1)+ ...
    crossEntropyLoss(forward(model.sharedClassifier,zs2),T2)+ ...
    crossEntropyLoss(forward(model.privateClassifier{2},zp2),T2)+ ...
    crossEntropyLoss(forward(model.jointClassifier{2},cat(1,zs2,zp2)),T2))/6;
alignment=coralLoss(zs1,zs2);terms=1;
if alignTarget
    alignment=alignment+coralLoss(zs1,zt)+coralLoss(zs2,zt);terms=3;
end
orth=(orthogonalityLoss(zs1,zp1)+orthogonalityLoss(zs2,zp2))/2;
loss=classLoss+cfg.lambdaAlign*alignment/terms+cfg.lambdaOrth*orth;
args={model.sharedEncoder.Learnables,model.privateEncoder{1}.Learnables, ...
    model.privateEncoder{2}.Learnables,model.sharedClassifier.Learnables, ...
    model.privateClassifier{1}.Learnables,model.privateClassifier{2}.Learnables, ...
    model.jointClassifier{1}.Learnables,model.jointClassifier{2}.Learnables};
G=cell(size(args));[G{:}]=dlgradient(loss,args{:});
end

function S=emptyLOSOSSSRState()
S.sharedEncoder=[];S.privateEncoder={[],[]};S.sharedClassifier=[];
S.privateClassifier={[],[]};S.jointClassifier={[],[]};
end

function [model,A,B]=updateLOSOSSSR(model,G,A,B,it,epoch,cfg)
rate=epochLearningRate(epoch,cfg);n=1;
[model.sharedEncoder,A.sharedEncoder,B.sharedEncoder]=adamupdate(model.sharedEncoder,G{n},A.sharedEncoder,B.sharedEncoder,it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
for k=1:2,n=n+1;[model.privateEncoder{k},A.privateEncoder{k},B.privateEncoder{k}]=adamupdate(model.privateEncoder{k},G{n},A.privateEncoder{k},B.privateEncoder{k},it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);end
n=n+1;[model.sharedClassifier,A.sharedClassifier,B.sharedClassifier]=adamupdate(model.sharedClassifier,G{n},A.sharedClassifier,B.sharedClassifier,it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);
for k=1:2,n=n+1;[model.privateClassifier{k},A.privateClassifier{k},B.privateClassifier{k}]=adamupdate(model.privateClassifier{k},G{n},A.privateClassifier{k},B.privateClassifier{k},it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);end
for k=1:2,n=n+1;[model.jointClassifier{k},A.jointClassifier{k},B.jointClassifier{k}]=adamupdate(model.jointClassifier{k},G{n},A.jointClassifier{k},B.jointClassifier{k},it,rate,cfg.gradientDecay,cfg.squaredGradientDecay);end
end

%% ========================================================================
% METRICS AND RUN-LEVEL RESULTS
% =========================================================================
function M=binaryMetrics(YTrue,YPred,score,classNames,positiveClass)
y=string(YTrue(:));p=string(YPred(:));classes=string(classNames(:));
pos=string(positiveClass);neg=classes(classes~=pos);neg=neg(1);
tp=sum(y==pos&p==pos);tn=sum(y==neg&p==neg);fp=sum(y==neg&p==pos);fn=sum(y==pos&p==neg);
n=numel(y);acc=(tp+tn)/max(n,1);precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1);
f1=2*precision*recall/max(precision+recall,eps);specificity=tn/max(tn+fp,1);
balanced=(recall+specificity)/2;
pe=((tp+fp)*(tp+fn)+(fn+tn)*(fp+tn))/max(n^2,1);
kappa=(acc-pe)/max(1-pe,eps);
posCol=find(classes==pos,1);valid=isfinite(score(:,posCol));
if numel(unique(y(valid)))<2
    auc=NaN;
else
    [~,~,~,auc]=perfcurve(y(valid),double(score(valid,posCol)),pos);
end
M=struct('Accuracy',100*acc,'Precision',100*precision,'Recall',100*recall, ...
    'F1Score',100*f1,'BalancedAccuracy',100*balanced,'Kappa',100*kappa,'AUC',100*auc);
end

function T=addRunRow(T,repeat,protocol,setting,source,target,model,hypothesis,M,P,cfg)
sourceText=scaleIndexText(source,cfg);targetText=scaleIndexText(target,cfg);
direction=sourceText+" -> "+targetText;
row=table(repeat,string(protocol),string(setting),sourceText,targetText,direction, ...
    string(model),string(hypothesis),P.TrainN,P.ValidationN,P.UnlabelledTargetN,P.TestN, ...
    M.Accuracy,M.Precision,M.Recall,M.F1Score,M.BalancedAccuracy,M.Kappa,M.AUC, ...
    'VariableNames',["Repeat","Protocol","TransferSetting","TrainScale","TestScale", ...
    "Direction","Model","Hypothesis","TrainN","ValidationN","UnlabelledTargetN", ...
    "TestN","Accuracy","Precision","Recall","F1Score","BalancedAccuracy","Kappa","AUC"]);
T=[T;row];
end

function text=scaleIndexText(index,cfg)
index=index(:)';
text=strjoin(cfg.scaleNames(index),"+");
end

function S=summarizeRuns(T)
keys=["Protocol","TransferSetting","TrainScale","TestScale","Direction","Model","Hypothesis"];
metrics=["Accuracy","Precision","Recall","F1Score","BalancedAccuracy","Kappa","AUC"];
[G,K]=findgroups(T(:,cellstr(keys)));S=K;
S.N=splitapply(@numel,T.Repeat,G);
for metric=metrics
    x=double(T.(metric));
    S.(metric+"Mean")=splitapply(@meanFinite,x,G);
    S.(metric+"SD")=splitapply(@stdFinite,x,G);
    S.(metric+"SE")=splitapply(@standardErrorFinite,x,G);
    S.(metric+"CILow")=splitapply(@ciLowFinite,x,G);
    S.(metric+"CIHigh")=splitapply(@ciHighFinite,x,G);
end
end

function v=meanFinite(x),x=x(isfinite(x));if isempty(x),v=NaN;else,v=mean(x);end,end
function v=stdFinite(x),x=x(isfinite(x));if numel(x)<2,v=NaN;else,v=std(x);end,end
function v=standardErrorFinite(x),x=x(isfinite(x));if numel(x)<2,v=NaN;else,v=std(x)/sqrt(numel(x));end,end
function v=ciLowFinite(x),[v,~]=meanCI(x,0.05);end
function v=ciHighFinite(x),[~,v]=meanCI(x,0.05);end
function [lo,hi]=meanCI(x,alpha)
x=x(isfinite(x));n=numel(x);
if n<2,lo=NaN;hi=NaN;return;end
margin=tinv(1-alpha/2,n-1)*std(x)/sqrt(n);lo=mean(x)-margin;hi=mean(x)+margin;
end

function [C,Differences]=prespecifiedComparisons(T,cfg)
definitions = comparisonDefinitions();
metrics=["Accuracy","F1Score","AUC"];
C=table;Differences=table;
for d=1:height(definitions)
    def=definitions(d,:);
    A=selectModelRows(T,def.Protocol,def.SettingA,def.ModelA);
    B=selectModelRows(T,def.Protocol,def.SettingB,def.ModelB);
    keys=["Repeat","TrainScale","TestScale"];
    AA=A(:,cellstr([keys metrics]));
    BB=B(:,cellstr([keys metrics]));
    AA.Properties.VariableNames(4:end)=cellstr(metrics+"_A");
    BB.Properties.VariableNames(4:end)=cellstr(metrics+"_B");
    pairs=innerjoin(AA,BB,'Keys',cellstr(keys));
    for direction=unique(pairs.TestScale,'stable')'
        % Pairwise rows are separated by source and target; LOSO has one
        % source combination per target. Preserve every direction explicitly.
        sourceValues=unique(pairs.TrainScale(pairs.TestScale==direction),'stable');
        for source=sourceValues'
            Q=pairs(pairs.TestScale==direction & pairs.TrainScale==source,:);
            for metric=metrics
                rawDelta=Q.(metric+"_A")-Q.(metric+"_B");
                valid=isfinite(rawDelta);delta=rawDelta(valid);pairedRepeats=Q.Repeat(valid);n=numel(delta);
                if n>=2 && all(abs(delta)<eps)
                    p=1;ci=[0 0];stats=struct('tstat',0,'df',n-1);dz=0;
                elseif n>=2
                    [~,p,ci,stats]=ttest(delta,0,'Alpha',cfg.alpha);
                    dz=mean(delta)/max(std(delta),eps);
                else
                    p=NaN;ci=[NaN NaN];stats=struct('tstat',NaN,'df',NaN);dz=NaN;
                end
                directionText=source+" -> "+direction;
                C=[C;table(def.ComparisonID,def.Hypothesis,def.Protocol, ...
                    def.ContrastLabel,source,direction,directionText,metric,n, ...
                    mean(delta,'omitnan'),ci(1),ci(2),dz,stats.tstat,stats.df,p, ...
                    'VariableNames',["ComparisonID","Hypothesis","Protocol", ...
                    "Contrast","TrainScale","TestScale","Direction","Metric", ...
                    "PairedSplits","MeanDifferencePP","Lower95CI","Upper95CI", ...
                    "PairedCohenDz","TStatistic","DF","PValue"])]; %#ok<AGROW>
                for i=1:n
                    Differences=[Differences;table(def.ComparisonID,def.Hypothesis, ...
                        def.Protocol,def.ContrastLabel,source,direction,metric,pairedRepeats(i),delta(i), ...
                        'VariableNames',["ComparisonID","Hypothesis","Protocol", ...
                        "Contrast","TrainScale","TestScale","Metric","Repeat","DifferencePP"])]; %#ok<AGROW>
                end
            end
        end
    end
end

% Holm correction is applied only within prespecified metric x hypothesis x
% protocol families. It is not pooled over unrelated models or protocols.
C.HolmAdjustedP=nan(height(C),1);
[G,~]=findgroups(C(:,{'Metric','Hypothesis','Protocol'}));
for g=unique(G)'
    idx=find(G==g & isfinite(C.PValue));
    C.HolmAdjustedP(idx)=holmAdjust(C.PValue(idx));
end
C.SignificantAfterHolm=C.HolmAdjustedP<cfg.alpha;
C.DirectionOfEffect=strings(height(C),1);
for i=1:height(C)
    if C.MeanDifferencePP(i)>0,C.DirectionOfEffect(i)="Favours Model A";
    elseif C.MeanDifferencePP(i)<0,C.DirectionOfEffect(i)="Favours Model B";
    else,C.DirectionOfEffect(i)="No difference";end
end
end

function D=comparisonDefinitions()
ComparisonID=["A1";"A2";"A3";"B1";"B2_DG";"B2_UDA"];
Hypothesis=["H1";"H1";"H1";"H3";"H3";"H3"];
Protocol=["Pairwise";"LOSO";"LOSO";"Pairwise";"LOSO";"LOSO"];
SettingA=["UnsupervisedDomainAdaptation";"DomainGeneralization"; ...
    "UnsupervisedDomainAdaptation";"UnsupervisedDomainAdaptation"; ...
    "DomainGeneralization";"UnsupervisedDomainAdaptation"];
ModelA=["SR target-adapted";"SR source-aligned";"SR source-and-target-aligned"; ...
    "SSSR shared target-adapted";"SSSR shared transfer";"SSSR shared target-adapted"];
SettingB=["DomainGeneralization";"DomainGeneralization";"DomainGeneralization"; ...
    "UnsupervisedDomainAdaptation";"DomainGeneralization";"UnsupervisedDomainAdaptation"];
ModelB=["SSR source transfer";"SR pooled";"SR source-aligned"; ...
    "SR target-adapted";"SR source-aligned";"SR source-and-target-aligned"];
ContrastLabel=ModelA+" - "+ModelB;
D=table(ComparisonID,Hypothesis,Protocol,SettingA,ModelA,SettingB,ModelB,ContrastLabel);
end

function Q=selectModelRows(T,protocol,setting,model)
Q=T(T.Protocol==protocol & T.TransferSetting==setting & T.Model==model,:);
end

function adjusted=holmAdjust(p)
[sorted,order]=sort(p(:));m=numel(sorted);
q=(m-(1:m)'+1).*sorted;q=cummax(q);q=min(q,1);
adjusted=zeros(size(p(:)));adjusted(order)=q;adjusted=reshape(adjusted,size(p));
end

%% ========================================================================
% WITHIN-TARGET REFERENCES AND TRANSFER RETENTION
% =========================================================================
function [map,W]=matchedWithinScaleReferences(W)
CrossScaleModel=["RF";"SVM";"Boosted trees";"CNN";"SSR source transfer"; ...
    "SSR source ensemble";"SR target-adapted";"SR pooled";"SR source-aligned"; ...
    "SR source-and-target-aligned";"SSSR shared transfer";"SSSR shared target-adapted"];
ReferenceModel=repmat("SSR",numel(CrossScaleModel),1);
ReferenceType=repmat("Common matched target-specific SSR benchmark",numel(CrossScaleModel),1);
ReferenceType(CrossScaleModel=="SSR source transfer")="Architecture-matched SSR reference";
map=table(CrossScaleModel,ReferenceModel,ReferenceType);
required=["Repeat","Scale","Model","Accuracy","F1Score","AUC"];
assert(all(ismember(required,string(W.Properties.VariableNames))), ...
    'Matched within-target reference table is incomplete.');
end

function R=calculateTransferRetention(T,W,map,cfg)
metrics=["Accuracy","F1Score","AUC"];
R=table;
for i=1:height(T)
    modelMap=map(map.CrossScaleModel==T.Model(i),:);
    if isempty(modelMap),continue;end
    for metric=metrics
        reference=NaN;
        if ~isempty(W)
            q=W.Repeat==T.Repeat(i) & W.Scale==T.TestScale(i) & W.Model==modelMap.ReferenceModel(1);
            if any(q),reference=W.(metric)(find(q,1));end
        end
        cross=T.(metric)(i);
        loss=reference-cross;
        retention=100*cross/reference;
        R=[R;table(T.Repeat(i),T.Protocol(i),T.TransferSetting(i),T.TrainScale(i), ...
            T.TestScale(i),T.Direction(i),T.Model(i),metric,cross, ...
            modelMap.ReferenceModel(1),modelMap.ReferenceType(1),reference,loss,retention, ...
            'VariableNames',["Repeat","Protocol","TransferSetting","TrainScale", ...
            "TestScale","Direction","Model","Metric","CrossScaleValue", ...
            "ReferenceModel","ReferenceType","WithinTargetValue","TransferLossPP", ...
            "RetentionPercent"])]; %#ok<AGROW>
    end
end
end

function [C,D]=transferLossComparisons(R,cfg)
% H2 is tested only with the architecture-matched SSR contrast: zero-shot
% SSR source transfer versus supervised within-target SSR on the same repeat.
C=table;D=table;
if isempty(R),return;end
Q=R(R.Protocol=="Pairwise" & R.Model=="SSR source transfer" & ...
    ismember(R.Metric,["Accuracy","F1Score","AUC"]) & isfinite(R.WithinTargetValue),:);
for direction=unique(Q.Direction,'stable')'
    for metric=["Accuracy","F1Score","AUC"]
        z=Q(Q.Direction==direction & Q.Metric==metric,:);
        delta=z.CrossScaleValue-z.WithinTargetValue;
        valid=isfinite(delta);delta=delta(valid);repeats=z.Repeat(valid);n=numel(delta);
        if n>=2 && all(abs(delta)<eps)
            p=1;ci=[0 0];stats=struct('tstat',0,'df',n-1);dz=0;
        elseif n>=2
            [~,p,ci,stats]=ttest(delta,0,'Alpha',cfg.alpha);
            dz=mean(delta)/max(std(delta),eps);
        else
            p=NaN;ci=[NaN NaN];stats=struct('tstat',NaN,'df',NaN);dz=NaN;
        end
        C=[C;table("C1","H2","Pairwise", ...
            "SSR source transfer - within-target SSR",z.TrainScale(1),z.TestScale(1), ...
            direction,metric,n,mean(delta,'omitnan'),ci(1),ci(2),dz,stats.tstat,stats.df,p, ...
            'VariableNames',["ComparisonID","Hypothesis","Protocol","Contrast", ...
            "TrainScale","TestScale","Direction","Metric","PairedSplits", ...
            "MeanDifferencePP","Lower95CI","Upper95CI","PairedCohenDz", ...
            "TStatistic","DF","PValue"])]; %#ok<AGROW>
        for i=1:n
            D=[D;table("C1","H2","Pairwise", ...
                "SSR source transfer - within-target SSR",z.TrainScale(1),z.TestScale(1), ...
                metric,repeats(i),delta(i),'VariableNames',["ComparisonID","Hypothesis", ...
                "Protocol","Contrast","TrainScale","TestScale","Metric","Repeat","DifferencePP"])]; %#ok<AGROW>
        end
    end
end
C.HolmAdjustedP=nan(height(C),1);
for metric=unique(C.Metric,'stable')'
    idx=find(C.Metric==metric & isfinite(C.PValue));
    C.HolmAdjustedP(idx)=holmAdjust(C.PValue(idx));
end
C.SignificantAfterHolm=C.HolmAdjustedP<cfg.alpha;
C.DirectionOfEffect=strings(height(C),1);
for i=1:height(C)
    if C.MeanDifferencePP(i)>0,C.DirectionOfEffect(i)="Favours cross-scale transfer";
    elseif C.MeanDifferencePP(i)<0,C.DirectionOfEffect(i)="Favours within-target SSR";
    else,C.DirectionOfEffect(i)="No difference";end
end
end

function E=buildPublicationExports(T,S,C,D,R,cfg)
% Figure 2a: SSR directional transfer retention, including diagonal within-
% target SSR values when available.
if isempty(R)
    E.mainA=table;
else
    q=R(R.Protocol=="Pairwise" & R.Model=="SSR source transfer" & R.Metric=="F1Score",:);
    [G,K]=findgroups(q(:,["TrainScale","TestScale","Direction"]));
    K.CrossScaleF1Mean=splitapply(@meanFinite,q.CrossScaleValue,G);
    K.WithinTargetF1Mean=splitapply(@meanFinite,q.WithinTargetValue,G);
    K.TransferLossMeanPP=splitapply(@meanFinite,q.TransferLossPP,G);
    K.RetentionMeanPercent=splitapply(@meanFinite,q.RetentionPercent,G);
    K.RetentionSD=splitapply(@stdFinite,q.RetentionPercent,G);
    E.mainA=K;
    for s=cfg.scaleNames
        w=q(q.TestScale==s & isfinite(q.WithinTargetValue),:);
        if isempty(w),continue;end
        diagonal=table(s,s,s+" -> "+s,mean(w.WithinTargetValue),mean(w.WithinTargetValue), ...
            0,100,0,'VariableNames',E.mainA.Properties.VariableNames);
        E.mainA=[E.mainA;diagonal]; %#ok<AGROW>
    end
end

% Main B: pairwise alignment and SSSR effects.
E.mainB=C(C.Metric=="F1Score" & ismember(C.ComparisonID,["A1","B1"]),:);

% Main C: LOSO DG performance plus its two primary contrasts.
models=["SSR source ensemble","SR pooled","SR source-aligned","SSSR shared transfer"];
E.mainC=S(S.Protocol=="LOSO" & S.TransferSetting=="DomainGeneralization" & ...
    ismember(S.Model,models),:);

% Main D: LOSO target-adaptation effects. B2_DG remains available to
% annotate panel C; A3 and B2_UDA define panel D.
E.mainD=C(C.Metric=="F1Score" & ismember(C.ComparisonID,["A2","A3","B2_DG","B2_UDA"]),:);

end

