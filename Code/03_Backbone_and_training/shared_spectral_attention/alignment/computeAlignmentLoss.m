function L = computeAlignmentLoss(embeddings,method)
%COMPUTEALIGNMENTLOSS Average pairwise alignment across active scales.
method = upper(string(method));
if numel(embeddings) < 2
    L = dlarray(single(0));
    return;
end
switch method
    case "CORAL"
        total = dlarray(single(0));
        count = 0;
        for i = 1:numel(embeddings)-1
            for j = i+1:numel(embeddings)
                total = total + coralLoss(embeddings{i},embeddings{j});
                count = count + 1;
            end
        end
        L = total/count;
    case "NONE"
        L = dlarray(single(0));
    otherwise
        error('Alignment method %s is not implemented.',method);
end
end
