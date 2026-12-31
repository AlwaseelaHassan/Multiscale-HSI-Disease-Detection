function out = predictFusionModel(model,Xall,cfg,returnRepresentations)
%PREDICTFUSIONMODEL Batched predictions for one active configuration.
if nargin < 4, returnRepresentations = false; end
active = model.activeScaleIdx;
N = size(Xall{active(1)},3);
scores = [];
repStore = struct;

for first = 1:cfg.training.miniBatchSize:N
    idx = first:min(first+cfg.training.miniBatchSize-1,N);
    Xcell = cell(1,numel(active));
    for j = 1:numel(active)
        Xcell{j} = dlarray(single(Xall{active(j)}(:,:,idx)),'CTB');
    end
    f = fusionForward(model,Xcell,"predict");
    logits = stripdims(f.logits);
    logits = logits - max(logits,[],1);
    p = exp(logits)./(sum(exp(logits),1)+1e-8);
    if isempty(scores)
        scores = zeros(N,size(p,1),'single');
        if returnRepresentations && model.type=="SSSR"
            names = ["full","shared","private"];
            for q = 1:numel(names)
                raw = stripdims(f.components.(names(q)));
                repStore.(names(q)) = zeros(N,size(raw,1),'single');
            end
        end
    end
    scores(idx,:) = gather(extractdata(p))';
    if returnRepresentations && model.type=="SSSR"
        names = ["full","shared","private"];
        for q = 1:numel(names)
            repStore.(names(q))(idx,:) = gather(extractdata(f.components.(names(q))))';
        end
    end
end

[~,predictedIndex] = max(scores,[],2);
out.scores = scores;
out.predictedIndex = predictedIndex;
if returnRepresentations && model.type=="SSSR"
    out.representations = repStore;
end
end
