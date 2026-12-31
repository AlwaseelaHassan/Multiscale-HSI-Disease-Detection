function export_cross_scale_transfer(mode)
root=fileparts(fileparts(mfilename('fullpath')));
base=fullfile(root,'05_Cross_scale_transfer_Figure2','results');
in=fullfile(base,mode); out=fullfile(base,"PlotData_"+string(mode));
if ~isfolder(out),mkdir(out);end
T=readtable(fullfile(in,'cross_scale_F1_by_repeat.csv'),'TextType','string');
W=readtable(fullfile(in,'within_target_F1_by_repeat.csv'),'TextType','string');
Q=T(T.Protocol=="Pairwise" & T.Model=="SSR source transfer",:);
A=table; B=table; L=table;
scales=["Leaf","GC","UAS"];
for s=scales
 for d=scales
  ref=W(W.Scale==d,:); ref=sortrows(ref,'Repeat');
  if s==d, cf=mean(ref.F1Score); else
    rr=Q(Q.TrainScale==s & Q.TestScale==d,:); rr=sortrows(rr,'Repeat');
    assert(isequal(rr.Repeat,ref.Repeat),'Unmatched reference repetitions'); cf=mean(rr.F1Score);
  end
  wf=mean(ref.F1Score); A=[A;table(s,d,cf,wf,100*cf/wf,'VariableNames',{'TrainScale','TestScale','CrossScaleF1Mean','WithinTargetF1Mean','RetentionRatioOfMeansPercent'})]; %#ok<AGROW>
  if s==d,continue;end
  K=T(T.Protocol=="Pairwise" & T.TrainScale==s & T.TestScale==d,:);
  a=condition(K,"SSR source transfer"); b=condition(K,"SR target-adapted"); c=condition(K,"SSSR shared target-adapted");
  assert(isequal(a.Repeat,b.Repeat,c.Repeat)); n=height(a);
  B=[B;table(a.Repeat,repmat(s,n,1),repmat(d,n,1),b.F1Score-a.F1Score,c.F1Score-b.F1Score,'VariableNames',{'Repeat','TrainScale','TestScale','Target adaptation','Additional SSSR'})]; %#ok<AGROW>
 end
end
writetable(A,fullfile(out,'Figure2a_transfer_arrows.csv'));
writetable(B,fullfile(out,'Figure2b_pairwise_effects_matched.csv'));
DG=T(T.Protocol=="LOSO" & T.TransferSetting=="DomainGeneralization",:);
write_wide_table(DG,'Repeat',{'TestScale','Model'},'F1Score',fullfile(out,'Figure2c_LOSO_F1.csv'));
for d=scales
 K=T(T.Protocol=="LOSO" & T.TestScale==d,:);
 a=condition(K,"SR pooled"); b=condition(K,"SR source-aligned"); c=condition(K,"SR source-and-target-aligned"); e=condition(K,"SSSR shared transfer"); f=condition(K,"SSSR shared target-adapted");
 assert(isequal(a.Repeat,b.Repeat,c.Repeat,e.Repeat,f.Repeat)); n=height(a);
 values=[b.F1Score-a.F1Score,c.F1Score-b.F1Score,e.F1Score-b.F1Score,f.F1Score-c.F1Score];
 labels=["Source alignment","Target adaptation","SSSR without adaptation","SSSR with adaptation"];
 for j=1:4
  L=[L;table(a.Repeat,repmat(d,n,1),repmat(labels(j),n,1),values(:,j),'VariableNames',{'Repeat','TestScale','Effect','Difference_pp'})]; %#ok<AGROW>
 end
end
write_wide_table(L,'Repeat',{'TestScale','Effect'},'Difference_pp',fullfile(out,'Figure2d_LOSO_effects.csv'));
end
function Q=condition(T,model)
Q=sortrows(T(T.Model==model,:),'Repeat'); assert(height(Q)==10,'Expected 10 matched repetitions for %s',model);
end
