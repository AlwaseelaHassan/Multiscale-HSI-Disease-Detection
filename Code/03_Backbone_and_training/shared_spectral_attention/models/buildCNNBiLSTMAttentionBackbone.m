function encoder = buildCNNBiLSTMAttentionBackbone(embeddingDim,cfg,prefix)
%BUILDCNNBILSTMATTENTIONBACKBONE Reusable spectral CNN-BiLSTM-attention block.
%
% The encoder accepts a hyperspectral cube BANDS x DATES x BATCH. Each date
% is treated as one wavelength sequence. CNN and BiLSTM operate along
% wavelength, attention is normalized along wavelength, date embeddings are
% projected, and the date embeddings are averaged to one sample embedding.

prefix = string(prefix);
H = cfg.backbone.biLSTMHiddenUnits;
featureDim = 2*H;

encoder.featureNet = dlnetwork([
    sequenceInputLayer(1,Normalization="none",Name=prefix+"_input")
    convolution1dLayer(cfg.backbone.kernelSizes(1),cfg.backbone.convFilters(1), ...
        Padding="same",Name=prefix+"_conv1")
    reluLayer(Name=prefix+"_relu1")
    convolution1dLayer(cfg.backbone.kernelSizes(2),cfg.backbone.convFilters(2), ...
        Padding="same",Name=prefix+"_conv2")
    reluLayer(Name=prefix+"_relu2")
    bilstmLayer(H,OutputMode="sequence",Name=prefix+"_bilstm")
    ]);

encoder.attentionNet = dlnetwork([
    sequenceInputLayer(featureDim,Normalization="none",Name=prefix+"_attn_input")
    fullyConnectedLayer(cfg.backbone.attentionHiddenUnits,Name=prefix+"_attn_fc1")
    tanhLayer(Name=prefix+"_attn_tanh")
    fullyConnectedLayer(1,Name=prefix+"_attn_score")
    ]);

encoder.projection = dlnetwork([
    featureInputLayer(featureDim,Normalization="none",Name=prefix+"_proj_input")
    dropoutLayer(cfg.backbone.dropout,Name=prefix+"_dropout")
    fullyConnectedLayer(embeddingDim,Name=prefix+"_embedding")
    ]);

encoder.embeddingDim = embeddingDim;
encoder.featureDim = featureDim;
encoder.prefix = prefix;
end
