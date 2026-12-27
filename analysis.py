"""Bayesian NFL score-margin forecasting: conjugate rating model + temporal validation."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import null_space
from scipy.stats import t, norm
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, brier_score_loss, log_loss, accuracy_score

PRIOR_HOME=2.0
PRIOR_HOME_SD=3.0
PRIOR_TEAM_SD=3.0
PRIOR_NOISE_SD=14.5
PRIOR_ALPHA=3.0
TEST_START_WEEK=13
COLOR={"navy":"#172e47","teal":"#097f73","blue":"#196eaf","muted":"#64798a","gold":"#bd7724","grid":"#dce5ec"}

def load_regular_season(path):
    raw=pd.read_csv(path)
    required={"Date","time","Away","Home","GA","GH","week"}
    if set(raw.columns)!=required: raise ValueError("Unexpected schedule schema.")
    d=raw.copy()
    for c in ["Away","Home"]:
        d[c]=d[c].astype(str).str.strip()
    for c in ["GA","GH","week"]:
        d[c]=pd.to_numeric(d[c],errors="raise")
        if d[c].isna().any() or (d[c]<0).any() or not np.equal(d[c],d[c].astype(int)).all():
            raise ValueError("Scores and week labels must be nonnegative integers.")
        d[c]=d[c].astype(int)
    if (d.Home==d.Away).any() or d.duplicated().any(): raise ValueError("Invalid duplicate/self games.")
    playoffs=int((d.week>18).sum())
    d=d[d.week.between(1,18)].copy()
    # Date strings repeat via blank cells. Preserve original order when filling.
    date=d.Date.astype(str).str.strip().replace("",np.nan).ffill()
    if date.isna().any(): raise ValueError("Missing starting date.")
    d["game_date"]=pd.to_datetime(date.map(lambda s:s+" "+("2025" if "Jan" in s else "2024")),format="%a %b %d %Y")
    if not d.game_date.is_monotonic_increasing: raise ValueError("Dates must be ordered chronologically.")
    d["original_week"]=d.week
    # Three Jan 5 records are mislabeled week 17. Only regular-season Jan games are eligible.
    mask=(d.week==17)&(d.game_date.dt.month==1)
    d.loc[mask,"week"]=18
    repaired=int(mask.sum())
    if d.groupby("week").apply(lambda g:pd.concat([g.Home,g.Away]).value_counts().max(),include_groups=False).max()>1:
        raise ValueError("A team appears twice in a corrected week.")
    team_games=pd.concat([d.Home,d.Away]).value_counts()
    if len(d)!=272 or len(team_games)!=32 or not (team_games==17).all():
        raise ValueError("Expected 272 games, 32 teams and 17 games per team.")
    # Cross-week dates must not overlap for expanding-origin validation.
    by_week=d.groupby("week").game_date.agg(["min","max"])
    if not all(by_week["max"].iloc[i]<by_week["min"].iloc[i+1] for i in range(len(by_week)-1)):
        raise ValueError("Weeks overlap in time.")
    d["margin"]=d.GH-d.GA
    if (d.margin==0).any():
        raise ValueError("Tie outcomes require a separate policy; this supplied season has none.")
    d["home_win"]=(d.margin>0).astype(int)
    return d,{"input_records":len(raw),"regular_season_games":len(d),"postseason_excluded":playoffs,
              "corrected_week_labels":repaired,"teams":len(team_games),"games_per_team":17,"ties":int((d.margin==0).sum())}

def team_basis(teams):
    """Orthonormal coordinates on the sum-zero rating subspace."""
    return null_space(np.ones((1,len(teams))))

def design_matrix(games,teams,basis):
    mapping={name:i for i,name in enumerate(teams)}
    home=np.array([mapping[x] for x in games.Home])
    away=np.array([mapping[x] for x in games.Away])
    return np.column_stack([np.ones(len(games)),basis[home]-basis[away]])

class BayesianRatings:
    """Normal-inverse-gamma posterior with an identifiable sum-zero team rating."""
    def __init__(self,teams):
        self.teams=list(teams);self.basis=team_basis(self.teams)
        k=len(teams)
        self.m0=np.zeros(k);self.m0[0]=PRIOR_HOME
        # Conditional on sigma^2, beta covariance = sigma^2*V0.
        scales=np.array([PRIOR_HOME_SD]+[PRIOR_TEAM_SD]*(k-1))
        self.V0=np.diag((scales/PRIOR_NOISE_SD)**2)
        self.a0=PRIOR_ALPHA;self.b0=(self.a0-1)*PRIOR_NOISE_SD**2

    def fit(self,games):
        X=design_matrix(games,self.teams,self.basis);y=games.margin.to_numpy(float)
        P0=np.linalg.inv(self.V0)
        self.V=np.linalg.inv(P0+X.T@X)
        self.m=self.V@(P0@self.m0+X.T@y)
        self.a=self.a0+len(y)/2
        # Numerically stable sum of squared residuals and prior distance.
        z=self.m-self.m0
        self.b=self.b0+0.5*(np.sum((y-X@self.m)**2)+z@P0@z)
        self.n=len(y)
        return self

    def predict(self,games):
        X=design_matrix(games,self.teams,self.basis)
        mean=X@self.m
        var_factor=1+np.einsum("ij,jk,ik->i",X,self.V,X)
        scale=np.sqrt((self.b/self.a)*var_factor)
        df=2*self.a
        # P(continuous future margin > 0); supplied evaluation games contain no ties.
        return {"mean":mean,"probability":t.cdf(mean/scale,df),
                "lo80":mean+t.ppf(.1,df)*scale,"hi80":mean+t.ppf(.9,df)*scale,
                "lo95":mean+t.ppf(.025,df)*scale,"hi95":mean+t.ppf(.975,df)*scale}

    def rating_summary(self):
        B=np.column_stack([np.zeros(len(self.teams)),self.basis])
        mean=B@self.m
        scale=np.sqrt((self.b/self.a)*np.einsum("ij,jk,ik->i",B,self.V,B))
        q=t.ppf(.975,2*self.a)
        return pd.DataFrame({"team":self.teams,"rating":mean,"lower95":mean-q*scale,
                             "upper95":mean+q*scale}).sort_values("rating",ascending=False)

    def home_advantage(self):
        s=np.sqrt(self.b/self.a*self.V[0,0]);q=t.ppf(.975,2*self.a)
        return {"mean":float(self.m[0]),"lower95":float(self.m[0]-q*s),"upper95":float(self.m[0]+q*s)}

def simple_ratings(train,test,teams):
    """Opponent-unadjusted average net point differential per team, adjusting the home edge."""
    h=train.margin.mean()
    points={k:[] for k in teams}
    for row in train.itertuples():
        points[row.Home].append(row.margin-h)
        points[row.Away].append(-row.margin+h)
    ratings={k:np.mean(v) if v else 0.0 for k,v in points.items()}
    margin=np.array([h+ratings[r.Home]-ratings[r.Away] for r in test.itertuples()])
    return margin,norm.cdf(margin/PRIOR_NOISE_SD)

def rolling_predictions(d,teams):
    rows=[]
    for week in range(TEST_START_WEEK,19):
        train=d[d.week<week];test=d[d.week==week]
        if train.game_date.max()>=test.game_date.min(): raise ValueError("Temporal leakage detected.")
        model=BayesianRatings(teams).fit(train)
        pred=model.predict(test)
        simple_mean,simple_prob=simple_ratings(train,test,teams)
        # Baseline learns only the prior weeks' unconditional mean margin and win fraction.
        baseline_mean=float(train.margin.mean());baseline_prob=float(train.home_win.mean())
        for i,(_,g) in enumerate(test.iterrows()):
            rows.append({"week":week,"training_games":len(train),"date":g.game_date.date().isoformat(),
                         "home":g.Home,"away":g.Away,"actual_margin":int(g.margin),"home_win":int(g.home_win),
                         "bayes_margin":float(pred["mean"][i]),"bayes_win_probability":float(pred["probability"][i]),
                         "lower80":float(pred["lo80"][i]),"upper80":float(pred["hi80"][i]),
                         "lower95":float(pred["lo95"][i]),"upper95":float(pred["hi95"][i]),
                         "baseline_margin":baseline_mean,"baseline_win_probability":baseline_prob,
                         "simple_margin":float(simple_mean[i]),"simple_win_probability":float(simple_prob[i])})
    return pd.DataFrame(rows)

def evaluate(pred):
    results=[]
    for model,name in [("baseline","Home-only baseline"),("simple","Average differential"),("bayes","Bayesian ratings")]:
        y=pred.actual_margin;win=pred.home_win
        margin=pred[f"{model}_margin"];p=pred[f"{model}_win_probability"]
        results.append({"model":name,"mae":float(mean_absolute_error(y,margin)),
                        "rmse":float(np.sqrt(mean_squared_error(y,margin))),
                        "winner_accuracy":float(accuracy_score(win,p>=.5)),
                        "brier":float(brier_score_loss(win,p)),
                        "log_loss":float(log_loss(win,p,labels=[0,1])),
                        "roc_auc":float(roc_auc_score(win,p))})
    coverage={f"coverage_{pi}":float(((pred.actual_margin>=pred[f"lower{pi}"])&(pred.actual_margin<=pred[f"upper{pi}"])).mean()) for pi in [80,95]}
    coverage.update({f"mean_width_{pi}":float((pred[f"upper{pi}"]-pred[f"lower{pi}"]).mean()) for pi in [80,95]})
    return pd.DataFrame(results),coverage

def plot_outputs(out,pred,metrics,ratings,home,coverage):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":13,"axes.titleweight":"bold","axes.titlecolor":COLOR["navy"],"grid.color":COLOR["grid"]})
    def save(fig,name):
        fig.savefig(out/name,dpi=170,bbox_inches="tight",pad_inches=.15);plt.close(fig)
    # Comparable models by margin error and win probability error.
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained")
    names=["Home only","Avg. differential","Bayesian ratings"];cl=[COLOR["muted"],COLOR["blue"],COLOR["teal"]]
    for a,k,title,label in [(ax[0],"mae","Score-margin error","MAE (points)"),(ax[1],"brier","Win probability error","Brier score")]:
        vals=metrics[k].to_numpy()
        a.barh(np.arange(3),vals,color=cl,height=.62);a.set_yticks(np.arange(3),names);a.invert_yaxis()
        a.set_xlim(0,max(vals)*1.24); a.set_title(title);a.set_xlabel(label+" · lower is better")
        for i,v in enumerate(vals):a.text(v+max(vals)*.025,i,f"{v:.3f}" if k=="brier" else f"{v:.2f}",va="center")
        a.grid(axis="x",alpha=.55)
    fig.suptitle(f"Forward-test model comparison | {len(pred)} games",fontsize=15,fontweight="bold",color=COLOR["navy"]);save(fig,"model_comparison.png")

    # Team ratings estimated after week 18, separate from forecast validation.
    r=ratings.sort_values("rating").reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(9,10),layout="constrained")
    i=np.arange(len(r))
    ax.hlines(i,r.lower95,r.upper95,color=COLOR["blue"],alpha=.7,lw=1.5)
    ax.scatter(r.rating,i,c=np.where(r.rating>=0,COLOR["teal"],COLOR["gold"]),s=31,zorder=3)
    ax.axvline(0,color=COLOR["muted"],ls="--")
    ax.set_yticks(i,r.team);ax.set_xlabel("Latent point rating vs league-average team (95% credible interval)")
    ax.set_title("End-of-regular-season posterior team ratings")
    ax.grid(axis="x",alpha=.6);save(fig,"posterior_team_ratings.png")

    # Show all games in last evaluation week with actual margin and interval.
    w=pred[pred.week==18].sort_values("bayes_margin").reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(10,6.5),layout="constrained")
    i=np.arange(len(w));labels=w.away+" @ "+w.home
    ax.hlines(i,w.lower80,w.upper80,color=COLOR["blue"],lw=2,alpha=.85,label="80% predictive interval")
    ax.scatter(w.bayes_margin,i,color=COLOR["teal"],s=32,label="Predicted mean",zorder=3)
    ax.scatter(w.actual_margin,i,marker="x",color=COLOR["gold"],s=40,label="Observed margin",zorder=4)
    ax.axvline(0,ls="--",color=COLOR["muted"]);ax.set_yticks(i,labels,fontsize=8.5)
    ax.set_title("Week 18 predictions made before the week | 16 games");ax.set_xlabel("Home score minus away score (points)")
    ax.legend(loc="lower right",fontsize=8);ax.grid(axis="x",alpha=.5);save(fig,"week18_predictions.png")

    fig,ax=plt.subplots(1,2,figsize=(10.5,4.3),layout="constrained")
    weeks=sorted(pred.week.unique())
    for m,l,c in [("baseline","Home only",COLOR["muted"]),("simple","Avg. differential",COLOR["blue"]),("bayes","Bayesian ratings",COLOR["teal"])]:
        errors=[mean_absolute_error(pred.loc[pred.week<=w,"actual_margin"],pred.loc[pred.week<=w,f"{m}_margin"]) for w in weeks]
        ax[0].plot(weeks,errors,"o-",label=l,color=c,lw=2)
    ax[0].set(title="Cumulative forward-test error",xlabel="Evaluation week",ylabel="Cumulative MAE (points)",xticks=weeks)
    ax[0].legend(fontsize=8);ax[0].grid(alpha=.5)
    targets=[80,95];actual=[100*coverage["coverage_80"],100*coverage["coverage_95"]]
    x=np.arange(2);w=.32
    ax[1].bar(x-w/2,targets,w,color=COLOR["muted"],label="Nominal");ax[1].bar(x+w/2,actual,w,color=COLOR["teal"],label="Observed")
    for j,v in enumerate(actual):ax[1].text(j+w/2,v+1,f"{v:.1f}%",ha="center",fontsize=9)
    ax[1].set(xticks=x,xticklabels=["80% interval","95% interval"],ylim=(0,108),title="Predictive interval coverage",ylabel="Percent of games")
    ax[1].legend(fontsize=8);ax[1].grid(axis="y",alpha=.5);save(fig,"temporal_validation.png")

def run(data_path="data/schedule_2024_scores.csv",output_dir="outputs"):
    p=Path(data_path);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    d,quality=load_regular_season(p);teams=sorted(set(d.Home)|set(d.Away))
    pred=rolling_predictions(d,teams);metrics,coverage=evaluate(pred)
    final=BayesianRatings(teams).fit(d)
    ratings=final.rating_summary();home=final.home_advantage()
    # Output only derived predictions and aggregates, not the original raw course file.
    metrics.to_csv(out/"evaluation_metrics.csv",index=False,float_format="%.6f")
    pred.to_csv(out/"rolling_predictions.csv",index=False,float_format="%.6f")
    ratings.to_csv(out/"posterior_team_ratings.csv",index=False,float_format="%.6f")
    summary={"data_quality":quality,"data_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
             "initial_training_games":int((d.week<TEST_START_WEEK).sum()),"evaluation_games":len(pred),
             "evaluation_weeks":list(range(TEST_START_WEEK,19)),
             "metrics":metrics.to_dict(orient="records"),"predictive_interval_checks":coverage,
             "final_home_advantage":home,"prior":{"home_mean":PRIOR_HOME,"home_sd":PRIOR_HOME_SD,"team_coordinate_sd":PRIOR_TEAM_SD,"noise_sd":PRIOR_NOISE_SD,"inverse_gamma_shape":PRIOR_ALPHA},
             "final_ratings_use_all_regular_season_games":True,
             "software":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"matplotlib":matplotlib.__version__}}
    (out/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    plot_outputs(out,pred,metrics,ratings,home,coverage)
    return summary

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--data",default="data/schedule_2024_scores.csv");parser.add_argument("--output",default="outputs")
    args=parser.parse_args();print(json.dumps(run(args.data,args.output),indent=2))
