function [positiveName,positiveIndex] = resolvePositiveClass(classNames)
%RESOLVEPOSITIVECLASS Infer diseased/positive class robustly.
classNames = string(classNames(:));
low = lower(strtrim(classNames));
diseaseTokens = ["diseased","disease","infected","infection","positive", ...
    "unhealthy","symptomatic","rust","stress","stressed","1"];
healthyTokens = ["healthy","control","negative","normal","0"];

positiveIndex = [];
for i = 1:numel(low)
    if any(contains(low(i),diseaseTokens))
        positiveIndex = i;
        break;
    end
end
if isempty(positiveIndex)
    healthyIdx = [];
    for i = 1:numel(low)
        if any(contains(low(i),healthyTokens))
            healthyIdx = i;
            break;
        end
    end
    if ~isempty(healthyIdx) && numel(low)==2
        positiveIndex = setdiff(1:2,healthyIdx);
    else
        positiveIndex = min(2,numel(low));
        warning('Could not infer positive class confidently. Using class %s.',classNames(positiveIndex));
    end
end
positiveName = classNames(positiveIndex);
end
