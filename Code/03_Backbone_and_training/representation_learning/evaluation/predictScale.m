function out = predictScale(model,X,scaleIndex,cfg)
%PREDICTSCALE Batched predictions, embeddings, and wavelength attention.
N = size(X,3);
classCount = [];

scores = [];
embeddingStore = struct;
attentionStore = struct;

for first = 1:cfg.training.miniBatchSize:N
    idx = first:min(first+cfg.training.miniBatchSize-1,N);
    xb = dlarray(single(X(:,:,idx)),'CTB');
    f = modelForwardScale(model,xb,scaleIndex,"predict");
    logits = stripdims(f.logits);
    logits = logits - max(logits,[],1);
    p = exp(logits)./(sum(exp(logits),1)+1e-8);

    if isempty(scores)
        classCount = size(p,1);
        scores = zeros(N,classCount,'single');
        fieldsE = fieldnames(f.embedding);
        for q = 1:numel(fieldsE)
            d = size(stripdims(f.embedding.(fieldsE{q})),1);
            embeddingStore.(fieldsE{q}) = zeros(N,d,'single');
        end
        fieldsA = fieldnames(f.attention);
        for q = 1:numel(fieldsA)
            b = size(stripdims(f.attention.(fieldsA{q})),1);
            attentionStore.(fieldsA{q}) = zeros(b,N,'single');
        end
    end

    scores(idx,:) = gather(extractdata(p))';
    fieldsE = fieldnames(f.embedding);
    for q = 1:numel(fieldsE)
        embeddingStore.(fieldsE{q})(idx,:) = gather(extractdata(f.embedding.(fieldsE{q})))';
    end
    fieldsA = fieldnames(f.attention);
    for q = 1:numel(fieldsA)
        attentionStore.(fieldsA{q})(:,idx) = gather(extractdata(f.attention.(fieldsA{q})));
    end
end

[~,mx] = max(scores,[],2);
out.scores = scores;
out.predictedIndex = mx;
out.embeddings = embeddingStore;
out.attention = attentionStore;
end
