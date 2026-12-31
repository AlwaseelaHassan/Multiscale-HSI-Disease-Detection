%% run_SR_SSR_SSSR_comparison.m
% Corrected SR / SSR / SSSR comparison with wavelength attention.
%
% SR  : one shared-weight encoder; common representation only.
% SSR : one independent encoder per scale; scale-specialized mixed features.
% SSSR : one shared encoder + one private encoder per scale; explicit
%       shared/private decomposition with alignment + nonredundancy loss.
%
% The same CNN-BiLSTM-attention backbone template is used throughout.



rootDir = fileparts(mfilename('fullpath'));
addpath(genpath(rootDir));
addpath(genpath(fullfile(rootDir,"..","shared_spectral_attention")));
addpath(fullfile(rootDir,"..","..","01_Data_and_preprocessing","spectral_input_preprocessing"));

cfg = createDefaultConfig(rootDir);
validateEnvironment(cfg);

if ~isfolder(cfg.outputDir), mkdir(cfg.outputDir); end
if ~isfolder(cfg.cacheDir), mkdir(cfg.cacheDir); end

fprintf('\n============================================================\n');
fprintf('SR / SSR / SSSR Wavelength-Attention Framework %s\n', cfg.version);
fprintf('============================================================\n');

fprintf('\n[1/6] Loading and harmonizing multiscale data...\n');
data = loadMultiscaleData(cfg);

fprintf('Common wavelength grid: %.1f-%.1f nm, step %.1f nm, %d bands\n', ...
    data.wavelengths(1), data.wavelengths(end), cfg.data.commonGridStepNm, ...
    numel(data.wavelengths));
fprintf('Matched biological samples: %d\n', data.numSamples);
for s = 1:numel(cfg.scales)
    fprintf('  %-4s: %d dates\n', cfg.scales(s), size(data.X{s},2));
end

fprintf('\n[2/6] Running architecture preflight...\n');
runArchitecturePreflight(data,cfg);

modelTypes = ["SR","SSR","SSSR"];
allMetrics = table();
allAttentionSummary = table();

fprintf('\n[3/6] Running %d matched repetitions...\n', cfg.numRuns);

for runIndex = 1:cfg.numRuns
    fprintf('\n------------------------------------------------------------\n');
    fprintf('RUN %02d / %02d\n', runIndex, cfg.numRuns);
    fprintf('------------------------------------------------------------\n');

    split = createMatchedSplit(data.labels,cfg,runIndex);
    D = prepareRunData(data,split,cfg);

    splitTable = table(data.sampleID, data.plotID, string(data.labels), ...
        repmat("",data.numSamples,1), ...
        'VariableNames',{'SampleID','Plot_ID','Class','Partition'});
    splitTable.Partition(split.trainIdx) = "Train";
    splitTable.Partition(split.validationIdx) = "Validation";
    splitTable.Partition(split.testIdx) = "Test";
    writetable(splitTable, fullfile(cfg.outputDir, ...
        sprintf('Split_Run%02d.csv',runIndex)));

    for m = 1:numel(modelTypes)
        modelType = modelTypes(m);
        fprintf('\n%s | Run %02d\n', modelType, runIndex);

        rng(cfg.baseSeed + 1000*runIndex + m, 'twister');
        model = buildModel(modelType,D,cfg);
        numParameters = countTrainableParameters(model);
        fprintf('Trainable parameters: %s\n', string(numParameters));

        [model,history] = trainMultiscaleModel(model,D,cfg,runIndex);
        evalOut = evaluateModel(model,D,cfg,runIndex);

        metricsRun = evalOut.metrics;
        metricsRun.Run = repmat(runIndex,height(metricsRun),1);
        metricsRun.Seed = repmat(cfg.baseSeed+runIndex,height(metricsRun),1);
        metricsRun.Model = repmat(modelType,height(metricsRun),1);
        metricsRun.NumParameters = repmat(numParameters,height(metricsRun),1);
        metricsRun = movevars(metricsRun, ...
            {'Run','Seed','Model'},'Before',1);
        allMetrics = [allMetrics; metricsRun]; %#ok<AGROW>

        runDir = fullfile(cfg.outputDir, ...
            sprintf('Run_%02d',runIndex), char(modelType));
        if ~isfolder(runDir), mkdir(runDir); end

        exportEmbeddings(evalOut,D,modelType,runIndex,runDir);
        clear model evalOut
    end
end

fprintf('\nRepresentation embeddings exported.\n');
