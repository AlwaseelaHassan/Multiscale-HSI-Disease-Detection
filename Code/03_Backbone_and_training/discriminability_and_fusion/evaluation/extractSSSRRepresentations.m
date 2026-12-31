function R = extractSSSRRepresentations(model,Xall,cfg)
%EXTRACTSSSRREPRESENTATIONS Frozen full/shared/private SSSR embeddings.
if model.type ~= "SSSR"
    error('extractSSSRRepresentations requires an SSSR model.');
end
p = predictFusionModel(model,Xall,cfg,true);
R = p.representations;
end
