function checkDiscriminabilityFusionModels(data,cfg)
%CHECKDISCRIMINABILITYFUSIONMODELS Check the model and probe execution paths.
%
% This does NOT create an experimental result. It performs one gradient/Adam
% step on tiny temporary models so runtime/API problems are caught before the
% long experiment begins.

split = createMatchedSplit(data.labels,cfg,999);
D = prepareRunData(data,split,cfg);
idx = balancedMiniBatchIndices(D.train.Y,min(8,numel(D.train.Y)));

% Common single-scale baseline path.
model = buildFusionModel("BASE",1,D,cfg);
model = oneStep(model,D,idx,cfg,"BASE 1-scale");
p = predictFusionModel(model,D.validation.X,cfg,false);
if any(~isfinite(p.scores),'all'), error('BASE prediction preflight failed.'); end
Rtr = extractSingleScaleRepresentation(model,D.train.X,1,cfg);
Rva = extractSingleScaleRepresentation(model,D.validation.X,1,cfg);
M = fitProbeAndEvaluate(Rtr.full,D.train.Y,Rva.full,D.validation.Y,D.classNames,cfg);
if ~isfinite(M.F1), error('BASE representation probe preflight failed.'); end
fprintf('  BASE 1-scale gradient + Adam + prediction + probe passed.\n');

% Only multiscale SR/SSR/SSSR are used in the actual experiment.
configs = {[1 2],[1 2 3]};
for modelType = cfg.modelTypes
    for k = 1:numel(configs)
        active = configs{k};
        model = buildFusionModel(modelType,active,D,cfg);
        model = oneStep(model,D,idx,cfg,modelType+" "+string(numel(active))+"-scale");
        p = predictFusionModel(model,D.validation.X,cfg,modelType=="SSSR");
        if any(~isfinite(p.scores),'all')
            error('%s prediction preflight failed.',modelType);
        end
        fprintf('  %s %d-scale gradient + Adam + prediction passed.\n',modelType,numel(active));
    end
end

% Reuse a three-scale model for individual-scale representation extraction.
for modelType = cfg.modelTypes
    model = buildFusionModel(modelType,[1 2 3],D,cfg);
    for s = 1:3
        R = extractSingleScaleRepresentation(model,D.validation.X,s,cfg);
        fields = fieldnames(R);
        if isempty(fields), error('%s within-scale extraction failed.',modelType); end
        for f = 1:numel(fields)
            if any(~isfinite(R.(fields{f})),'all')
                error('%s within-scale representation contains non-finite values.',modelType);
            end
        end
    end
end
fprintf('  Three-scale SR/SSR/SSSR -> individual-scale representation extraction passed.\n');

% Fig. 3c frozen-probe path.
model = buildFusionModel("SSSR",[1 2],D,cfg);
Rtr = extractSSSRRepresentations(model,D.train.X,cfg);
Rva = extractSSSRRepresentations(model,D.validation.X,cfg);
M = fitProbeAndEvaluate(Rtr.full,D.train.Y,Rva.full,D.validation.Y,D.classNames,cfg);
if ~isfinite(M.F1), error('SSSR fused probe preflight returned invalid F1.'); end
fprintf('  SSSR fused frozen-representation probe passed.\n');
fprintf('Discriminability and fusion model checks passed.\n');
end

function model = oneStep(model,D,idx,cfg,label)
[Xcell,T] = makeFusionTrainingBatch(D,idx,model.activeScaleIdx);
[parts,grads] = dlfeval(@modelGradients,model,Xcell,T,D.classWeights,cfg);
v = double(gather(extractdata(parts.total)));
if ~isfinite(v), error('%s preflight returned non-finite loss.',label); end
grads = clipGradientTables(grads,cfg.training.gradientClipNorm);
[~,names] = flattenFusionModelNetworks(model);
av=cell(numel(names),1); as=cell(numel(names),1);
[model,~,~] = updateFusionModelAdam(model,grads,av,as,1,cfg.training.initialLearnRate,cfg);
end

function idx = balancedMiniBatchIndices(Y,nMax)
classes = categories(Y);
idx=[];
for k=1:numel(classes)
    q=find(Y==classes{k});
    take=min(max(1,floor(nMax/numel(classes))),numel(q));
    idx=[idx; q(1:take)]; %#ok<AGROW>
end
idx=idx(:)';
end
