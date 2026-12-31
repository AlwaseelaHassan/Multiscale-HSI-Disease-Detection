function model = buildSSSRModel(D,cfg)
%BUILDSSSRMODEL SSSR: explicit shared/private decomposition.
model.type = "SSSR";
model.sharedEncoder = buildCNNBiLSTMAttentionBackbone( ...
    cfg.embedding.SSSRShared,cfg,"sssr_shared");
model.privateEncoders = cell(1,3);
for s = 1:3
    model.privateEncoders{s} = buildCNNBiLSTMAttentionBackbone( ...
        cfg.embedding.SSSRPrivate,cfg,"sssr_private_"+lower(D.scales(s)));
end
model.classifier = buildClassifier( ...
    cfg.embedding.SSSRShared+cfg.embedding.SSSRPrivate, ...
    D.numClasses,cfg,"sssr_classifier");
end
