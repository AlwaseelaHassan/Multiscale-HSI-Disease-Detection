function [nets,names] = flattenModelNetworks(model)
%FLATTENMODELNETWORKS Return every dlnetwork and a stable path name.
nets = {};
names = strings(0,1);

switch model.type
    case "SR"
        [nets,names] = addEncoder(nets,names,model.encoder,"encoder");
    case "SSR"
        for s = 1:3
            [nets,names] = addEncoder(nets,names,model.encoders{s},"encoders."+s);
        end
    case "SSSR"
        [nets,names] = addEncoder(nets,names,model.sharedEncoder,"sharedEncoder");
        for s = 1:3
            [nets,names] = addEncoder(nets,names,model.privateEncoders{s},"privateEncoders."+s);
        end
end
nets{end+1} = model.classifier;
names(end+1,1) = "classifier";
end

function [nets,names] = addEncoder(nets,names,encoder,prefix)
nets = [nets,{encoder.featureNet,encoder.attentionNet,encoder.projection}];
names = [names; prefix+".featureNet"; prefix+".attentionNet"; prefix+".projection"];
end
