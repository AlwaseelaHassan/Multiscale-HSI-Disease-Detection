function out = fusionForward(model,Xcell,mode)
%FUSIONFORWARD Forward pass for one active configuration.
if nargin < 3, mode = "predict"; end
mode = string(mode);
K = model.numActiveScales;
if numel(Xcell) ~= K
    error('fusionForward expected %d active scale inputs but received %d.',K,numel(Xcell));
end

switch model.type
    case "BASE"
        [z,~] = encoderForward(model.encoder,Xcell{1},mode);
        rep = z;
        out.components.full = rep;

    case "SR"
        z = cell(1,K);
        for j = 1:K
            [z{j},~] = encoderForward(model.encoder,Xcell{j},mode);
        end
        rep = z{1};
        for j = 2:K, rep = rep + z{j}; end
        rep = rep/K;
        out.components.sharedByScale = z;
        out.components.shared = rep;
        out.components.full = rep;

    case "SSR"
        z = cell(1,K);
        for j = 1:K
            [z{j},~] = encoderForward(model.encoders{j},Xcell{j},mode);
        end
        rep = z{1};
        for j = 2:K, rep = cat(1,rep,z{j}); end
        out.components.scaleSpecializedByScale = z;
        out.components.full = rep;

    case "SSSR"
        zs = cell(1,K);
        zp = cell(1,K);
        for j = 1:K
            [zs{j},~] = encoderForward(model.sharedEncoder,Xcell{j},mode);
            [zp{j},~] = encoderForward(model.privateEncoders{j},Xcell{j},mode);
        end
        zShared = zs{1};
        for j = 2:K, zShared = zShared + zs{j}; end
        zShared = zShared/K;
        zPrivate = zp{1};
        for j = 2:K, zPrivate = cat(1,zPrivate,zp{j}); end
        rep = cat(1,zShared,zPrivate);
        out.components.sharedByScale = zs;
        out.components.privateByScale = zp;
        out.components.shared = zShared;
        out.components.private = zPrivate;
        out.components.full = rep;

    otherwise
        error('Unknown model type: %s',model.type);
end

if mode == "forward"
    out.logits = forward(model.classifier,rep);
else
    out.logits = predict(model.classifier,rep);
end
end
