function model = buildSSRModel(D,cfg)
%BUILDSSRMODEL SSR: independent scale-specialized mixed representations.
model.type = "SSR";
model.encoders = cell(1,3);
for s = 1:3
    model.encoders{s} = buildCNNBiLSTMAttentionBackbone( ...
        cfg.embedding.SSR,cfg,"ssr_"+lower(D.scales(s)));
end
model.classifier = buildClassifier(cfg.embedding.SSR,D.numClasses,cfg,"ssr_classifier");
end
