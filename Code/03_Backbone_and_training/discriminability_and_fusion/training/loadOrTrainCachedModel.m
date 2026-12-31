function [model,source,modelFile] = loadOrTrainCachedModel(modelType,active,D,cfg,runIndex,configCode,seedOffset)
%LOADORTRAINCACHEDMODEL Train each unique experimental model at most once.
%
% If the model MAT file already exists, it is loaded and reused for every
% downstream analysis (performance, Fig. 3c probes, and within-scale probes).

modelType = string(modelType);
configCode = string(configCode);
if ~isfolder(cfg.modelCacheDir), mkdir(cfg.modelCacheDir); end
fileStem = sprintf('Run%02d_%s_%s.mat',runIndex,char(modelType),char(configCode));
modelFile = fullfile(cfg.modelCacheDir,fileStem);

if isfile(modelFile)
    S = load(modelFile,'model');
    if ~isfield(S,'model')
        error('Cached model file %s does not contain variable model.',modelFile);
    end
    model = S.model;
    source = "LoadedCache";
    return;
end

rng(cfg.baseSeed + 100000*runIndex + seedOffset,'twister');
model = buildFusionModel(modelType,active,D,cfg);
model = trainFusionModel(model,D,cfg,runIndex,configCode);
safeSaveStruct(modelFile,struct('model',model,'runIndex',runIndex, ...
    'modelType',modelType,'configCode',configCode,'active',active));
source = "Trained";
end
