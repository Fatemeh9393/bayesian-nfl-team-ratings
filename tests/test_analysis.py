import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import BayesianRatings, team_basis, design_matrix, rolling_predictions, evaluate, load_regular_season

class RatingTests(unittest.TestCase):
    def setUp(self):
        self.teams=["A","B","C","D"]
        self.games=pd.DataFrame({"Home":["A","B","C","D","A","B","C","D"],
                                 "Away":["B","C","D","A","C","D","A","B"],
                                 "margin":[7,2,-4,-1,8,1,-6,-3]})
    def test_team_basis(self):
        B=team_basis(self.teams)
        np.testing.assert_allclose(np.ones(4)@B,0,atol=1e-12)
        np.testing.assert_allclose(B.T@B,np.eye(3),atol=1e-12)
    def test_design_swap(self):
        g=pd.DataFrame({"Home":["A","B"],"Away":["B","A"]})
        X=design_matrix(g,self.teams,team_basis(self.teams))
        np.testing.assert_allclose(X[0,1:],-X[1,1:]);self.assertTrue((X[:,0]==1).all())
    def test_identifiable_ratings(self):
        m=BayesianRatings(self.teams).fit(self.games)
        self.assertAlmostEqual(m.rating_summary().rating.sum(),0)
        self.assertTrue(np.all(np.linalg.eigvalsh(m.V)>0))
        self.assertGreater(m.b,0)
    def test_predictive_probabilities_and_intervals(self):
        m=BayesianRatings(self.teams).fit(self.games)
        p=m.predict(self.games)
        self.assertTrue(np.all((p["probability"]>0)&(p["probability"]<1)))
        self.assertTrue(np.all(p["lo95"]<p["lo80"]))
        self.assertTrue(np.all(p["hi95"]>p["hi80"]))
        np.testing.assert_allclose((p["lo80"]+p["hi80"])/2,p["mean"])
    def test_posterior_direction(self):
        games=pd.DataFrame({"Home":["A"]*30+["B"]*30,"Away":["B"]*30+["A"]*30,
                            "margin":[12]*30+[-10]*30})
        m=BayesianRatings(["A","B"]).fit(games)
        self.assertEqual(m.rating_summary().iloc[0].team,"A")
        self.assertGreater(m.predict(pd.DataFrame({"Home":["A"],"Away":["B"]}))["probability"][0],.5)
    def test_no_future_rows_change_earlier_forecast(self):
        # Controlled toy 18-week data: manipulate a later outcome and confirm earlier forecasts unchanged.
        rows=[]
        for w in range(1,19):
            for h,a,k in [("A","B",5),("C","D",-3)]:
                rows.append({"week":w,"Home":h,"Away":a,"margin":k,"home_win":int(k>0),
                              "game_date":pd.Timestamp("2024-09-01")+pd.Timedelta(days=7*w)})
        d=pd.DataFrame(rows)
        p=rolling_predictions(d,self.teams)
        d.loc[d.week==18,"margin"]+=100
        d.loc[d.week==18,"home_win"]=1
        p2=rolling_predictions(d,self.teams)
        x=p.week<18
        np.testing.assert_allclose(p.loc[x,"bayes_margin"],p2.loc[x,"bayes_margin"])
        np.testing.assert_allclose(p.loc[x,"bayes_win_probability"],p2.loc[x,"bayes_win_probability"])
        # Week 18 forecasts themselves are also frozen before its results.
        np.testing.assert_allclose(p.bayes_margin,p2.bayes_margin)
    def test_regular_season_when_csv_available(self):
        file=Path("data/schedule_2024_scores.csv")
        if not file.exists(): self.skipTest("Original CSV not bundled; supply authorized data to run integration check.")
        d,q=load_regular_season(file)
        self.assertEqual((len(d),q["corrected_week_labels"],q["teams"]),(272,3,32))
        self.assertEqual(len(rolling_predictions(d,sorted(set(d.Home)|set(d.Away)))),93)

if __name__=="__main__": unittest.main()
