function [model,avgGrad,avgSqGrad] = updateModelAdam(model,gradients,avgGrad,avgSqGrad,iteration,learnRate,cfg)
%UPDATEMODELADAM Adam update for every dlnetwork in the model.
[~,names] = flattenModelNetworks(model);
for i = 1:numel(names)
    net = getModelNetwork(model,names(i));
    [net,avgGrad{i},avgSqGrad{i}] = adamupdate( ...
        net,gradients{i},avgGrad{i},avgSqGrad{i},iteration,learnRate, ...
        cfg.training.gradientDecay,cfg.training.squaredGradientDecay);
    model = setModelNetwork(model,names(i),net);
end
end
