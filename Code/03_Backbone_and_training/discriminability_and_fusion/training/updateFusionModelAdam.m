function [model,avgGrad,avgSqGrad] = updateFusionModelAdam(model,gradients,avgGrad,avgSqGrad,iteration,learnRate,cfg)
%UPDATEFUSIONMODELADAM Adam update for all networks in a fusion model.
[~,names] = flattenFusionModelNetworks(model);
for i = 1:numel(names)
    net = getFusionModelNetwork(model,names(i));
    [net,avgGrad{i},avgSqGrad{i}] = adamupdate( ...
        net,gradients{i},avgGrad{i},avgSqGrad{i},iteration,learnRate, ...
        cfg.training.gradientDecay,cfg.training.squaredGradientDecay);
    model = setFusionModelNetwork(model,names(i),net);
end
end
