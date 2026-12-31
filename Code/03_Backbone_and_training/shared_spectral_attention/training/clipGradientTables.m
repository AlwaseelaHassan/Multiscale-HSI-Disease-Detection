function gradients = clipGradientTables(gradients,maxNorm)
%CLIPGRADIENTTABLES Per-network global-norm clipping and finite checks.
if isempty(maxNorm) || maxNorm <= 0, return; end
for g = 1:numel(gradients)
    tab = gradients{g};
    sq = 0;
    for r = 1:height(tab)
        v = tab.Value{r};
        raw = gather(extractdata(v));
        if any(~isfinite(raw),'all')
            error('Non-finite gradient detected.');
        end
        sq = sq + sum(double(raw).^2,'all');
    end
    normValue = sqrt(sq);
    if normValue > maxNorm
        factor = maxNorm/(normValue+eps);
        for r = 1:height(tab)
            tab.Value{r} = tab.Value{r}*factor;
        end
    end
    gradients{g} = tab;
end
end
