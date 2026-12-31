function L = classificationLoss(logits,T,classWeights)
%CLASSIFICATIONLOSS Weighted cross-entropy for C x B logits and targets.
logits = stripdims(logits);
T = stripdims(T);
shifted = logits - max(logits,[],1);
E = exp(shifted);
P = E ./ (sum(E,1)+1e-8);
ce = -sum(T.*log(P+1e-8),1);
w = reshape(single(classWeights),[],1);
sampleWeights = sum(T.*w,1);
L = sum(ce.*sampleWeights) / (sum(sampleWeights)+1e-8);
end
