function out = modelForwardScale(model,X,scaleIndex,mode)
%MODELFORWARDSCALE Return logits, embeddings and wavelength attention for one scale.
if nargin < 4, mode = "predict"; end
mode = string(mode);

switch model.type
    case "SR"
        [z,a] = encoderForward(model.encoder,X,mode);
        rep = z;
        out.embedding.shared = z;
        out.attention.shared = a;

    case "SSR"
        [z,a] = encoderForward(model.encoders{scaleIndex},X,mode);
        rep = z;
        out.embedding.scaleSpecialized = z;
        out.attention.scaleSpecialized = a;

    case "SSSR"
        [zs,as] = encoderForward(model.sharedEncoder,X,mode);
        [zp,ap] = encoderForward(model.privateEncoders{scaleIndex},X,mode);
        rep = cat(1,zs,zp);
        out.embedding.shared = zs;
        out.embedding.private = zp;
        out.embedding.fused = rep;
        out.attention.shared = as;
        out.attention.private = ap;

    otherwise
        error('Unknown model type %s.',model.type);
end

if mode == "forward"
    out.logits = forward(model.classifier,rep);
else
    out.logits = predict(model.classifier,rep);
end
end
