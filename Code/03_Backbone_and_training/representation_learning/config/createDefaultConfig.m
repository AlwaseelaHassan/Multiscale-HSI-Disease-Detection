function cfg = createDefaultConfig(rootDir)
%CREATEDEFAULTCONFIG Central configuration for SR/SSR/SSSR framework.

if nargin < 1 || strlength(string(rootDir)) == 0
    rootDir = fileparts(fileparts(mfilename('fullpath')));
end

cfg.version = "Representation learning";
cfg.rootDir = string(rootDir);
cfg.scales = ["Leaf","GC","UAS"];
cfg.numRuns = 10;
cfg.baseSeed = 24031;

% -------------------------------------------------------------------------
% Data
% -------------------------------------------------------------------------
cfg.data.files = [ ...
    "Leaf.mat", ...
    "GC.mat", ...
    "UAS.mat"];

cfg.data.dataVariables = [ ...
    "Leaf_Data", ...
    "Ground_Canopy_Data", ...
    "UAV_Canopy_Data"];

cfg.data.labelVariables = [ ...
    "Leaf_Labels", ...
    "Ground_Canopy_Labels", ...
    "UAV_Canopy_Labels"];

cfg.data.wavelengthVariables = [ ...
    "Leaf_Wavelengths", ...
    "Ground_Canopy_Wavelengths", ...
    "UAV_Canopy_Wavelengths"];

% Fallbacks are used only when a wavelength vector is absent from a MAT file.
% Replace these with exact sensor band-center vectors before biological
% interpretation of wavelength-specific attention.
cfg.data.fallbackRangesNm = [350 2500; 350 2500; 400 2500];
cfg.data.commonGridStepNm = 5;

% Repeated matched train/validation/test partitions.
cfg.split.trainFraction = 0.60;
cfg.split.validationFraction = 0.20;
cfg.split.testFraction = 0.20;

% -------------------------------------------------------------------------
% Shared CNN-BiLSTM-attention backbone template
% -------------------------------------------------------------------------
% Each acquisition date is treated as a spectrum. The CNN and BiLSTM run
% along wavelength, spectral attention is normalized over wavelength, and
% date-level embeddings are averaged to obtain one representation per
% biological sample. This keeps attention directly indexed by wavelength
% while allowing Leaf, GC and UAS to have different numbers of dates.
cfg.backbone.convFilters = [32 64];
cfg.backbone.kernelSizes = [5 3];
cfg.backbone.biLSTMHiddenUnits = 64;   % BiLSTM output has 2x this many channels.
cfg.backbone.attentionHiddenUnits = 32;
cfg.backbone.dropout = 0.30;

% Representation dimensions.
cfg.embedding.SR = 256;
cfg.embedding.SSR = 256;
cfg.embedding.SSSRShared = 128;
cfg.embedding.SSSRPrivate = 128;

% -------------------------------------------------------------------------
% Losses
% -------------------------------------------------------------------------
cfg.alignment.method = "CORAL";
cfg.loss.lambdaAlignment = 0.20;
cfg.loss.lambdaDifference = 0.05;

% -------------------------------------------------------------------------
% Training
% -------------------------------------------------------------------------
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
cfg.training.verboseEvery = 5;

% -------------------------------------------------------------------------
% Attention / export
% -------------------------------------------------------------------------
cfg.attention.enabled = true;
cfg.attention.returnWavelengthWeights = true;
cfg.attention.topK = 20;
cfg.export.sampleLevelAttention = true;
cfg.export.embeddings = true;

% Primary endpoint and statistics.
cfg.metrics.primary = "MacroF1";
cfg.statistics.primaryTest = "ttest";
cfg.statistics.runWilcoxonAlso = true;

% Output
cfg.outputDir = fullfile(cfg.rootDir,"..","..","07_Representation_evidence_Figure4","results","computed","embeddings");
cfg.cacheDir = fullfile(cfg.outputDir,"internal_cache");

end
