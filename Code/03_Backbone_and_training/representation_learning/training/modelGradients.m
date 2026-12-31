function [parts,gradients] = modelGradients(model,Xcell,T,classWeights,cfg)
%MODELGRADIENTS Loss and gradients for the complete multiscale model.
[~,parts] = computeTotalLoss(model,Xcell,T,classWeights,cfg);
[nets,~] = flattenModelNetworks(model);
learnables = cell(size(nets));
for i = 1:numel(nets)
    learnables{i} = nets{i}.Learnables;
end
gradients = cell(size(learnables));
[gradients{:}] = dlgradient(parts.total,learnables{:});
end
