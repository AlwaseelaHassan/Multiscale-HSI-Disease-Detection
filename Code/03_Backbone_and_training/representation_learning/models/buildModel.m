function model = buildModel(modelType,D,cfg)
%BUILDMODEL Dispatcher for corrected SR/SSR/SSSR definitions.
switch upper(string(modelType))
    case "SR"
        model = buildSRModel(D,cfg);
    case "SSR"
        model = buildSSRModel(D,cfg);
    case "SSSR"
        model = buildSSSRModel(D,cfg);
    otherwise
        error('Unknown model type: %s',string(modelType));
end
end
