function write_wide_table(T,runVar,groupVars,valueVar,outFile)
% Each column is a condition; each row is the same repeat across conditions.
keys = string(T.(groupVars{1}));
for k=2:numel(groupVars), keys=keys+" | "+string(T.(groupVars{k})); end
keys=replace(keys,"SSSR","SSSR");
levels=sort(unique(keys)); repeats=sort(unique(T.(runVar)));
A=nan(numel(repeats),numel(levels));
for i=1:height(T)
    r=find(repeats==T.(runVar)(i),1); c=find(levels==keys(i),1);
    assert(isnan(A(r,c)),'Duplicate condition/repeat in %s',outFile);
    A(r,c)=T.(valueVar)(i);
end
assert(~any(isnan(A),'all'),'Missing/nonfinite condition values in %s',outFile);
writecell([{'Run'},cellstr(levels(:)');num2cell([repeats(:),A])],outFile);
end
