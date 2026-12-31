function model = buildSRModel(D,cfg)
%BUILDSRMODEL SR: common representation only, shared weights across scales.
model.type = "SR";
model.encoder = buildCNNBiLSTMAttentionBackbone( ...
    cfg.embedding.SR,cfg,"sr_shared");
model.classifier = buildClassifier(cfg.embedding.SR,D.numClasses,cfg,"sr_classifier");
end
