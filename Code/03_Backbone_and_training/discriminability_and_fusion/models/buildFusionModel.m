function model = buildFusionModel(modelType,activeScaleIdx,D,cfg)
%BUILDFUSIONMODEL Build BASE/SR/SSR/SSSR for one active configuration.
%
% BASE is only a single-scale reference model. SR/SSR/SSSR are reserved for
% multiscale representation hypotheses.

modelType = upper(string(modelType));
activeScaleIdx = activeScaleIdx(:)';
K = numel(activeScaleIdx);

model.type = modelType;
model.activeScaleIdx = activeScaleIdx;
model.activeScaleNames = D.scales(activeScaleIdx);
model.numActiveScales = K;

switch modelType
    case "BASE"
        if K ~= 1
            error('BASE must contain exactly one active scale.');
        end
        model.encoder = buildCNNBiLSTMAttentionBackbone( ...
            cfg.embedding.Baseline,cfg,"baseline_"+lower(D.scales(activeScaleIdx)));
        inputDim = cfg.embedding.Baseline;

    case "SR"
        if K < 2
            error('SR is defined here only for multiscale configurations (>=2 scales).');
        end
        % One shared-weight encoder. Scale embeddings are mean-pooled.
        model.encoder = buildCNNBiLSTMAttentionBackbone( ...
            cfg.embedding.SR,cfg,"sr_shared");
        inputDim = cfg.embedding.SR;

    case "SSR"
        if K < 2
            error('SSR is defined here only for multiscale configurations (>=2 scales).');
        end
        % Independent scale-specialized encoders. Their mixed embeddings are
        % concatenated; there is no explicit shared/private decomposition.
        model.encoders = cell(1,K);
        for j = 1:K
            scaleName = lower(D.scales(activeScaleIdx(j)));
            model.encoders{j} = buildCNNBiLSTMAttentionBackbone( ...
                cfg.embedding.SSR,cfg,"ssr_"+scaleName);
        end
        inputDim = K*cfg.embedding.SSR;

    case "SSSR"
        if K < 2
            error('SSSR is defined here only for multiscale configurations (>=2 scales).');
        end
        % One common encoder plus one private encoder for each active scale.
        model.sharedEncoder = buildCNNBiLSTMAttentionBackbone( ...
            cfg.embedding.SSSRShared,cfg,"sssr_shared");
        model.privateEncoders = cell(1,K);
        for j = 1:K
            scaleName = lower(D.scales(activeScaleIdx(j)));
            model.privateEncoders{j} = buildCNNBiLSTMAttentionBackbone( ...
                cfg.embedding.SSSRPrivate,cfg,"sssr_private_"+scaleName);
        end
        inputDim = cfg.embedding.SSSRShared + K*cfg.embedding.SSSRPrivate;

    otherwise
        error('Unknown model type: %s',modelType);
end

model.classifier = buildClassifier(inputDim,D.numClasses,cfg,lower(modelType)+"_head");
end
