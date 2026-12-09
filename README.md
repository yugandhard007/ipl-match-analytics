# IPL Match Analytics (2008–2024): and why match outcomes can't be predicted from pre-match data

An end-to-end analysis of 1,095 IPL matches. It covers data cleaning, team clustering, association rules, a venue recommender, trend analysis and toss strategy. The match-prediction part includes a **leakage audit that overturns the original result.**

**Walk-through:** a short captioned tour of this case study ([full video](assets/walkthrough.mp4)).

![Walk-through](assets/walkthrough.gif)

## The headline: a leakage audit
My first match-outcome model scored **ROC-AUC 0.83**, and logistic regression beat every ensemble. The top feature was each team's win rate at the venue. I had computed it over *all* matches, including the match being predicted, and then evaluated on a random split.

I rebuilt every aggregate feature from **strictly earlier matches only** ([`src/leak_free_features.py`](src/leak_free_features.py)). That covers venue win %, team strength, toss conversion and venue experience, plus the Elo, form and head-to-head features, which were already leak-free. I then re-scored:

| Set-up | Logistic Regression AUC | LightGBM AUC |
|---|---|---|
| Original features, random split | 0.830 | 0.822 |
| Leak-free features, random split | 0.485 | 0.531 |
| **Leak-free, train 2008–21 → test 2022–24** | **0.485** | **0.493** |

**Conclusion: given only pre-match information (teams, venue, toss, history and form), IPL match winners are essentially unpredictable.** The 0.83 was the model reading the answer from its features. A unit test in the feature module checks that flipping a match's result never changes that match's own features.

## Other findings (unaffected by the leak)
- **Toss is a coin flip.** The toss winner wins 50.6% of matches. Captains choose to field first 64.3% of the time.
- **Toss strategy:** a decision tree recommends fielding first at venues averaging over 167 first-innings runs (67.9% accuracy, against 64% for always choosing "field").
- **Team clusters** (KMeans on win %, margins, toss conversion and venue familiarity): long-running title winners separate from short-lived franchises.
- **Data quality:** 4 franchise renames standardised, and 57 venue spellings merged into 37.
- **2025 check:** season-trend models called SRH's season but missed CSK's collapse and RCB's title.

![Team clusters](assets/team_clusters.png)

## What's in the notebook
| Section | Methods |
|---|---|
| 1. Preprocessing & features | missing-value reasoning, team/venue standardisation, prior-match counts, season phase, match importance |
| 2. Team clustering | KMeans (elbow, Kneedle, silhouette), PCA, t-SNE |
| 3. Pattern mining | Apriori association rules (support, confidence, lift) |
| 4 & 9. Match prediction | Logistic regression (L1/L2), RF, XGBoost, AdaBoost, LightGBM, CatBoost, Optuna, stacking, Elo ratings, rolling form, head-to-head |
| 5. Venue recommender | team–venue win rates with small-sample flags |
| 6. Trends | per-team regression across seasons, checked against 2025 |
| 7. Player of the Match | weighted KNN shortlist |
| 8. Toss strategy | decision tree with readable rules |
| **Leakage fix** | expanding-window features, temporal split, side-by-side comparison |

## Run it
```bash
pip install -r requirements.txt
# put IPL_2008-2024.csv in data/
jupyter notebook notebooks/ipl_match_analytics.ipynb
```

## Next steps
Ball-by-ball data (Cricsheet), playing XIs and pitch or weather reports are the only realistic route to a predictive signal. Even then, expect modest gains.

---
**Yugandhar Dhande** · [LinkedIn](https://www.linkedin.com/in/yugandhar-dhande/) · [GitHub](https://github.com/yugandhard007)
