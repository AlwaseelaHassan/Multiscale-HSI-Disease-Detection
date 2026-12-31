function [parts,gradients] = modelGradients(model,Xcell,T,classWeights,cfg)
%MODELGRADIENTS Gradients for one SR/SSR/SSSR fusion model.
parts = computeFusionLoss(model,Xcell,T,classWeights,cfg);
[nets,~] = flattenFusionModelNetworks(model);
learnables = cell(size(nets));
for i = 1:numel(nets), learnables{i} = nets{i}.Learnables; end
gradients = cell(size(learnables));
[gradients{:}] = dlgradient(parts.total,learnables{:});
end
