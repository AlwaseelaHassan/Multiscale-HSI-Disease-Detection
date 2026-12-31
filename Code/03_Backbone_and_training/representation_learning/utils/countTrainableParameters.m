function n = countTrainableParameters(model)
%COUNTTRAINABLEPARAMETERS Count all learnable scalar parameters once.
[nets,~] = flattenModelNetworks(model);
n = 0;
for i = 1:numel(nets)
    L = nets{i}.Learnables;
    for r = 1:height(L)
        n = n + numel(L.Value{r});
    end
end
end
