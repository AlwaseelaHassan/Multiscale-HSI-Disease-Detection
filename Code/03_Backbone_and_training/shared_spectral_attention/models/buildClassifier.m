function classifier = buildClassifier(inputDim,numClasses,cfg,prefix)
%BUILDCLASSIFIER Same classifier design for SR, SSR and SSSR.
prefix = string(prefix);
classifier = dlnetwork([
    featureInputLayer(inputDim,Normalization="none",Name=prefix+"_input")
    fullyConnectedLayer(64,Name=prefix+"_fc1")
    reluLayer(Name=prefix+"_relu")
    dropoutLayer(cfg.backbone.dropout,Name=prefix+"_dropout")
    fullyConnectedLayer(numClasses,Name=prefix+"_logits")
    ]);
end
