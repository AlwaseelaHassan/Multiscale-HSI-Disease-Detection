function cfg = createDiscriminabilityFusionConfig(rootDir)
%CREATEDISCRIMINABILITYFUSIONCONFIG Configuration for Figure 3 plus within-scale information.
%
% Model design:
%   * One common single-scale CNN-BiLSTM-attention baseline per scale.
%   * SR, SSR and SSSR are trained only for multiscale configurations.
%   * Every unique deep model is trained at most once per run and cached.
%   * The already-trained three-scale SR/SSR/SSSR models are reused for
%     within-scale information probes; they are never retrained for that analysis.

if nargin < 1 || strlength(string(rootDir)) == 0
    rootDir = fileparts(fileparts(mfilename('fullpath')));
end

cfg.version = "Discriminability and multiscale fusion";
cfg.rootDir = string(rootDir);
cfg.scales = ["Leaf","GC","UAS"];
cfg.numRuns = 10;
cfg.baseSeed = 24031;

% Data files and variables.
cfg.data.files = [ ...
    "Leaf.mat", ...
    "GC.mat", ...
    "UAS.mat"];
cfg.data.dataVariables = ["Leaf_Data","Ground_Canopy_Data","UAV_Canopy_Data"];
cfg.data.labelVariables = ["Leaf_Labels","Ground_Canopy_Labels","UAV_Canopy_Labels"];
cfg.data.wavelengthVariables = ["Leaf_Wavelengths","Ground_Canopy_Wavelengths","UAV_Canopy_Wavelengths"];
cfg.data.fallbackRangesNm = [350 2500; 350 2500; 400 2500];
cfg.data.commonGridStepNm = 5;

% Matched split shared by every model/configuration within a run.
cfg.split.trainFraction = 0.60;
cfg.split.validationFraction = 0.20;
cfg.split.testFraction = 0.20;

% Same CNN-BiLSTM-attention backbone template everywhere.
cfg.backbone.convFilters = [32 64];
cfg.backbone.kernelSizes = [5 3];
cfg.backbone.biLSTMHiddenUnits = 64;
cfg.backbone.attentionHiddenUnits = 32;
cfg.backbone.dropout = 0.30;

% Representation dimensions.
cfg.embedding.Baseline = 256;
cfg.embedding.SR = 256;
cfg.embedding.SSR = 256;
cfg.embedding.SSSRShared = 128;
cfg.embedding.SSSRPrivate = 128;

cfg.alignment.method = "CORAL";
cfg.loss.lambdaAlignment = 0.20;
cfg.loss.lambdaDifference = 0.05;

% Training.
cfg.training.maxEpochs = 100;
cfg.training.miniBatchSize = 32;
cfg.training.initialLearnRate = 1e-3;
cfg.training.gradientDecay = 0.9;
cfg.training.squaredGradientDecay = 0.999;
cfg.training.learnRateDropPeriod = 25;
cfg.training.learnRateDropFactor = 0.5;
cfg.training.gradientClipNorm = 5;
cfg.training.earlyStoppingPatience = 12;
cfg.training.useClassWeights = true;
cfg.training.verboseEvery = 10;

% Single-scale models: one common baseline only. These are reused in Fig. 3a,
% Fig. 3b and the within-scale information analysis.
cfg.baselineCodes = ["L","G","U"];
cfg.baselineNames = ["Leaf","GC","UAS"];
cfg.baselineScaleIdx = {1,2,3};

% Multiscale configurations: SR/SSR/SSSR are trained only for these four.
cfg.fusionCodes = ["LG","LU","GU","LGU"];
cfg.fusionNames = ["Leaf+GC","Leaf+UAS","GC+UAS","Leaf+GC+UAS"];
cfg.fusionScaleIdx = {[1 2],[1 3],[2 3],[1 2 3]};
cfg.modelTypes = ["SR","SSR","SSSR"];

% Metrics: F1 first and used for all main plots. Values are percent.
cfg.metrics.names = ["F1","BalancedAccuracy","Accuracy","AUC", ...
    "Kappa","Precision","Recall","Specificity"];
cfg.metrics.primary = "F1";

% Identical frozen ridge-logistic probe for every representation-information test.
cfg.probe.lambda = 1e-4;
cfg.probe.useClassWeights = true;

% Statistics for matched run-level effects.
cfg.statistics.alpha = 0.05;

% Output and cache.
cfg.outputDir = fullfile(cfg.rootDir,"..","..","06_Multiscale_fusion_Figure3","results","computed");
cfg.withinOutputDir = fullfile(cfg.rootDir,"..","..","04_Discriminability_Figure1","results","computed");
cfg.cacheDir = fullfile(cfg.outputDir,"internal_cache");
cfg.modelCacheDir = fullfile(cfg.cacheDir,"models");

% Mechanism controls are intentionally not run by default. SR-vs-baseline is
% labelled a shared-representation effect, not a pure alignment effect.
% A pure alignment effect would require an additional SR-no-alignment model.
cfg.optional.runPureAlignmentAblation = false;
cfg.optional.runPureSeparationAblation = false;
end
