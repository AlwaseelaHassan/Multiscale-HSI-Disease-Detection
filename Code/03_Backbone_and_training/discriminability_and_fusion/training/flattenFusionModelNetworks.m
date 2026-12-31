function [nets,names] = flattenFusionModelNetworks(model)
%FLATTENFUSIONMODELNETWORKS Return all trainable dlnetworks in stable order.
nets = {};
names = strings(0,1);

switch model.type
    case {"BASE","SR"}
        [nets,names] = addEncoder(nets,names,model.encoder,"encoder");
    case "SSR"
        for j = 1:model.numActiveScales
            [nets,names] = addEncoder(nets,names,model.encoders{j},"encoders."+j);
        end
    case "SSSR"
        [nets,names] = addEncoder(nets,names,model.sharedEncoder,"sharedEncoder");
        for j = 1:model.numActiveScales
            [nets,names] = addEncoder(nets,names,model.privateEncoders{j},"privateEncoders."+j);
        end
    otherwise
        error('Unknown model type %s.',model.type);
end
nets{end+1} = model.classifier;
names(end+1,1) = "classifier";
end

function [nets,names] = addEncoder(nets,names,encoder,prefix)
nets = [nets,{encoder.featureNet,encoder.attentionNet,encoder.projection}];
names = [names; prefix+".featureNet"; prefix+".attentionNet"; prefix+".projection"];
end
