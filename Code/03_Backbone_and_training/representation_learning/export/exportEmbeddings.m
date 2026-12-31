function exportEmbeddings(evalOut,D,modelType,runIndex,runDir)
%EXPORTEMBEDDINGS Save intermediate representations in wide CSV format.
for s = 1:3
    E = evalOut.embeddings{s};
    branches = string(fieldnames(E));
    for b = 1:numel(branches)
        branch = branches(b);
        if branch=="fused", continue; end % Not used in manuscript Figure 4.
        Z = E.(char(branch)); % samples x features
        n = size(Z,1);
        p = size(Z,2);
        T = table(repmat(runIndex,n,1),repmat(string(modelType),n,1), ...
            repmat(D.scales(s),n,1),repmat(branch,n,1),D.test.sampleID, ...
            string(D.test.Y), ...
            'VariableNames',{'Run','Model','Scale','Branch','SampleID','Class'});
        for j = 1:p
            T.(sprintf('F%03d',j)) = Z(:,j);
        end
        writetable(T,fullfile(runDir, ...
            sprintf('Embeddings_%s_%s.csv',char(D.scales(s)),char(branch))));
    end
end
end
