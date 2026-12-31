function [loss,parts] = computeTotalLoss(model,Xcell,T,classWeights,cfg)
%COMPUTETOTALLOSS Corrected losses for SR, SSR and SSSR.

classLoss = dlarray(single(0));
alignment = dlarray(single(0));
difference = dlarray(single(0));

switch model.type
    case "SR"
        z = cell(1,3);
        for s = 1:3
            out = modelForwardScale(model,Xcell{s},s,"forward");
            z{s} = out.embedding.shared;
            classLoss = classLoss + classificationLoss(out.logits,T,classWeights);
        end
        classLoss = classLoss/3;
        alignment = computeAlignmentLoss(z,cfg.alignment.method);
        loss = classLoss + cfg.loss.lambdaAlignment*alignment;

    case "SSR"
        for s = 1:3
            out = modelForwardScale(model,Xcell{s},s,"forward");
            classLoss = classLoss + classificationLoss(out.logits,T,classWeights);
        end
        classLoss = classLoss/3;
        loss = classLoss;

    case "SSSR"
        zs = cell(1,3);
        for s = 1:3
            out = modelForwardScale(model,Xcell{s},s,"forward");
            zs{s} = out.embedding.shared;
            classLoss = classLoss + classificationLoss(out.logits,T,classWeights);
            difference = difference + differenceLoss( ...
                out.embedding.shared,out.embedding.private);
        end
        classLoss = classLoss/3;
        difference = difference/3;
        alignment = computeAlignmentLoss(zs,cfg.alignment.method);
        loss = classLoss + cfg.loss.lambdaAlignment*alignment + ...
            cfg.loss.lambdaDifference*difference;

    otherwise
        error('Unknown model type: %s',model.type);
end

parts.classification = classLoss;
parts.alignment = alignment;
parts.difference = difference;
parts.total = loss;
end
