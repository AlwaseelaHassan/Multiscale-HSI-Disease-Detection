function runArchitecturePreflight(data,cfg)
%RUNARCHITECTUREPREFLIGHT Real gradient + Adam + prediction pass for all models.
split = createMatchedSplit(data.labels,cfg,999);
D = prepareRunData(data,split,cfg);
idx = 1:min(4,numel(D.train.Y));
[Xcell,T] = makeTrainingBatch(D,idx);

for modelType = ["SR","SSR","SSSR"]
    model = buildModel(modelType,D,cfg);
    [parts,gradients] = dlfeval(@modelGradients,model,Xcell,T,D.classWeights,cfg);
    v = double(gather(extractdata(parts.total)));
    if ~isfinite(v)
        error('Preflight produced non-finite %s loss.',modelType);
    end
    gradients = clipGradientTables(gradients,cfg.training.gradientClipNorm);
    [~,names] = flattenModelNetworks(model);
    avgGrad = cell(numel(names),1);
    avgSq = cell(numel(names),1);
    [model,~,~] = updateModelAdam(model,gradients,avgGrad,avgSq,1, ...
        cfg.training.initialLearnRate,cfg);
    probe = predictScale(model,D.validation.X{1}(:,:,1:min(3,size(D.validation.X{1},3))),1,cfg);
    if any(~isfinite(probe.scores),'all')
        error('%s prediction preflight returned non-finite scores.',modelType);
    end
    fprintf('  %s gradient + Adam + prediction preflight passed (loss %.4f).\n',modelType,v);
end
fprintf('Architecture preflight passed for SR, SSR and SSSR.\n');
end
