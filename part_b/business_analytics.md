**B1. Problem Formulation**


(a) ML Problem Formulation
Target Variable: items_sold — the number of items sold at a given store in a given month.
Candidate Input Features:

Store characteristics: store size, location type (urban/semi-urban/rural), competition density, monthly footfall
Promotion: promotion type (Flat Discount, BOGO, Free Gift, Category-Specific, Loyalty Points Bonus)
Temporal: month, year, is_festival, is_weekend, is_month_end
Customer demographics: available demographic features for that store's catchment area

Type of ML Problem: This is a supervised regression problem. The target variable items_sold is a continuous numerical value, which rules out classification. It is supervised because we have historical records of which promotion ran at each store and how many items were sold, giving us labelled training data.
The ultimate business goal — choosing the best promotion per store per month — can then be framed as a combinatorial optimisation step on top of the regression model: for each store and month, predict items_sold for all five promotion types and select the one with the highest predicted value.

(b) Why Items Sold is a Better Target than Revenue
Revenue (price × quantity) is influenced by factors outside the marketing team's control — seasonal price changes, discount depth, and product mix shifts. Two promotions could produce the same revenue but through very different mechanisms: one selling many cheap items, another selling few expensive ones. This makes revenue a noisy signal for measuring whether a promotion is actually driving customer engagement and footfall.
items_sold directly measures sales volume — how much product is moving — which is a cleaner and more stable signal of a promotion's effectiveness. It is not distorted by price fluctuations or margin differences across product categories.
The broader principle this illustrates is target variable alignment: the chosen target must directly reflect the behaviour you are trying to influence. When a target is a composite of multiple factors (like revenue = price × volume × mix), the model may learn to optimise the wrong factor. A well-chosen target variable is one that is directly caused by the intervention being studied, not indirectly correlated with it through confounding variables.

(c) Alternative to a Single Global Model
A single global model assumes that the relationship between promotions and sales is the same across all 50 stores, which is unlikely given that urban, semi-urban, and rural customers have very different shopping behaviours, income levels, and responses to promotion types.
A better strategy is a stratified or hierarchical modelling approach:

Option 1 — Segment-level models: Train one model per location type (urban, semi-urban, rural). Stores within the same segment share similar customer demographics and competitive environments, so a model trained on that segment will generalise better within it than a global model would.
Option 2 — Store-level models with shared structure: Use a hierarchical model (such as mixed-effects regression or a meta-learning approach) that learns a global baseline but allows each store to have its own adjustment. This is useful when individual stores have limited data on their own but can borrow statistical strength from similar stores.

Either approach is justified by the principle that model scope should match data homogeneity — grouping stores that behave similarly ensures the model learns meaningful patterns rather than averaging out real differences.


**B2. Data and EDA Strategy**



(a) Joining the Tables
The four tables would be joined as follows:

Transactions ↔ Store Attributes on store_id. This enriches each transaction with the store's location type, size, footfall, and competition density.
Transactions ↔ Promotion Details on promotion_id (or promotion_type + store_id + month). This brings in what promotion was active at that store during that period.
Transactions ↔ Calendar on transaction_date. This adds the is_weekend and is_festival flags for each date.

Grain of the final dataset: One row = one store × one month. Rather than modelling at the individual transaction level, we aggregate up to the store-month level because promotions are deployed at that granularity — a store runs one promotion for the whole month, and we want to predict total items sold for that store in that month.
Aggregations performed before modelling:

Sum items_sold across all transactions for that store and month → this becomes the target variable
Count distinct transaction dates to get active trading days (useful as an offset or feature)
Average or mode of is_festival and is_weekend days within the month → proportion of festival/weekend days
Store attributes are static so they join directly without aggregation
Promotion type is taken as-is since one promotion runs per store per month


(b) EDA Strategy
1. Promotion type vs average items sold (bar chart)
Plot mean items_sold for each of the five promotion types. This gives an immediate read on which promotions perform best on average across all stores. If one promotion type (e.g. BOGO) consistently outperforms others globally, it should be a strong feature and its interaction with store type becomes a priority to investigate. If there is little difference, promotion type alone may not be the dominant signal.
2. Promotion effectiveness by location type (grouped bar or heatmap)
Break the above down by location type — urban, semi-urban, rural. The hypothesis is that different customers respond differently to the same promotion (e.g. Loyalty Points may work better in urban stores with repeat customers, while Flat Discount may drive more volume in rural stores). If strong interactions exist, this justifies the stratified modelling strategy proposed in B1(c) and suggests creating interaction features like promotion_type × location_type.
3. Sales trend over time (line chart by month)
Plot average items_sold over months and years. This reveals seasonality (e.g. spikes around festivals or year-end) and long-term trends. Strong seasonality confirms that month, is_festival, and is_month_end are important features. A visible upward or downward trend across years confirms that year should be included and that a temporal train-test split is essential.
4. Competition density vs items sold (scatter plot)
Plot competition_density against items_sold with colour-coded promotion types. This checks whether stores in high-competition areas sell fewer items regardless of promotion, or whether certain promotions are more effective in competitive environments. If a clear negative relationship exists, competition_density should be included as a feature and possibly interacted with promotion type.
5. Distribution of items sold (histogram with log scale option)
Check for skewness, outliers, and multi-modality in the target variable. Heavily right-skewed targets can hurt linear models and may benefit from a log transformation. Outlier store-months (e.g. a store that had a one-off clearance event) should be identified and either removed or flagged with a dummy variable to prevent them from distorting model training.

(c) Handling the 80% No-Promotion Imbalance
How it affects the model: When 80% of records have no active promotion, the model sees far more examples of the baseline (no promotion) state than of any individual promotion type. As a result it may learn the no-promotion baseline very well but struggle to accurately distinguish the effect of different promotion types, since each promotion individually represents only a small fraction of the data. The model's predictions for promotion scenarios could be systematically biased toward the no-promotion average.
Steps to address it:

Stratified sampling: When splitting into train and test sets, stratify by promotion type to ensure all five promotion types are proportionally represented in both sets. This prevents any promotion from being underrepresented in training.
Separate models for promoted vs non-promoted periods: Train one model on no-promotion records to learn the baseline, and a second model only on records where a promotion was active. The second model focuses entirely on learning promotion effects without being diluted by the majority no-promotion class.
Oversample promoted records: Duplicate or oversample store-month records where a promotion was active during training, so the model sees more balanced exposure to promotion scenarios. This is simpler than separate models but less principled.
Include a binary has_promotion feature: If a single model is used, explicitly flagging whether a promotion is running helps the model learn the baseline shift cleanly, rather than forcing it to infer this from the absence of promotion type indicators.



**B3. Model Evaluation and Deployment**



(a) Train-Test Split, Metrics and Interpretation
How to set up the split:
With three years of monthly data across 50 stores, the dataset has a natural time ordering that must be respected. The correct approach is a temporal split — train on the first 28–30 months and hold out the final 6 months as the test set. This simulates real deployment: the model learns from the past and is evaluated on its ability to predict future store-month outcomes it has never seen.
A further refinement is walk-forward validation (also called rolling-origin cross-validation): train on months 1–12, evaluate on month 13; then train on months 1–13, evaluate on month 14, and so on. This produces multiple evaluation windows and gives a more robust estimate of generalisation performance than a single holdout.
Why random split is inappropriate:
A random split allows future data points to appear in the training set, meaning the model trains on December 2024 data and is then asked to predict March 2023 — a scenario that could never occur in production. This produces artificially optimistic metrics because the model has implicitly seen patterns from the future. It also fails to test the model's ability to generalise forward in time, which is the only thing that matters in deployment.
Evaluation metrics:

RMSE (Root Mean Squared Error): Measures average prediction error in the same units as items_sold. Because it squares errors before averaging, it penalises large mistakes heavily. In business terms, a large RMSE means the model occasionally makes very wrong recommendations — directing a store to run the wrong promotion by a wide margin — which is costly. RMSE should be interpreted relative to the average items sold (e.g. an RMSE of 30 on an average of 200 items sold is 15% error, which is meaningful).
MAE (Mean Absolute Error): The average absolute difference between predicted and actual items sold, with no extra penalty for large errors. More interpretable than RMSE for communicating to non-technical stakeholders ("on average the model's predictions are off by X items per store per month").
Promotion Ranking Accuracy: Since the ultimate goal is choosing the best promotion, not predicting an exact count, a business-relevant metric is how often the model correctly identifies the highest-performing promotion for each store-month. Even if the predicted item counts are imprecise, if the model consistently picks the right promotion type, it is delivering business value.


(b) Explaining Different Recommendations via Feature Importance
The model recommends Loyalty Points Bonus in December and Flat Discount in March for Store 12. To investigate and explain this, the approach is as follows:
Investigation using feature importance:
First, examine the global feature importances from the Random Forest to understand which features the model relies on most across all predictions. If month, is_festival, and is_month_end rank highly, it immediately suggests that the December vs March difference is driven by seasonality.
Next, use SHAP (SHapley Additive exPlanations) values for Store 12's specific December and March predictions. SHAP assigns each feature a contribution value for a single prediction, showing exactly how much each feature pushed the predicted items_sold up or down for each promotion type. This allows a direct comparison: in December, which features make Loyalty Points Bonus score highest, and in March, which features make Flat Discount score highest.
Likely explanation:
December is a peak shopping month with high footfall and festival activity. Customers are already motivated to spend, so a Loyalty Points Bonus rewards that existing intent and builds long-term retention without cannibalising margin. In March (a quieter month), foot traffic and baseline spend are lower, so a Flat Discount provides a direct price incentive that draws in cost-sensitive customers who otherwise would not visit.
Communicating to the marketing team:
Avoid raw SHAP numbers — instead translate findings into a simple table or chart showing the top three reasons for each recommendation. For example: "In December, the model recommends Loyalty Points because festival season and high footfall historically amplify the effect of reward-based promotions at Store 12. In March, low competition density and below-average footfall make price-based promotions more effective at driving volume." This connects the model's logic to reasoning the marketing team already intuitively understands, building trust in the system.

(c) End-to-End Deployment Process
Saving the model:
Once training is complete, the full scikit-learn pipeline (preprocessor + model) is serialised using joblib.dump() and saved to a central location — either a cloud storage bucket (e.g. AWS S3, GCS) or a model registry such as MLflow. Saving the entire pipeline rather than just the model weights ensures that the same preprocessing steps (encoding, scaling) are applied consistently at inference time without any manual intervention.
Preparing and feeding new monthly data:
At the start of each month, an automated data pipeline runs the following steps: pull the latest store attributes, promotion calendar, and calendar flags for the upcoming month; join them into the same store-month grain used during training; run the same feature engineering steps (date extraction, aggregations, encoding) to produce a feature matrix with identical columns to the training data. This prepared dataset is then passed to pipeline.predict(). Since the goal is to select the best promotion, the pipeline runs five inference passes per store — one for each promotion type — and the promotion with the highest predicted items_sold is selected as the recommendation for that store.
Monitoring for degradation:
Three layers of monitoring should be in place:

Prediction distribution monitoring: Each month, log the distribution of predicted items_sold across all stores. If the distribution shifts significantly compared to historical predictions (e.g. all predictions suddenly cluster near zero or spike unrealistically), this signals a data pipeline issue or a covariate shift in the input features — the real world has drifted away from the training distribution.
Ground truth comparison: At the end of each month, actual items_sold figures become available. Compute RMSE and MAE against the model's earlier predictions for that month and track these metrics over time on a dashboard. A sustained upward trend in error over 2–3 consecutive months is a reliable trigger for retraining.
Feature drift detection: Monitor the distribution of key input features (e.g. competition_density, footfall, month) each month using statistical tests such as the Population Stability Index (PSI) or KL divergence. If a feature's distribution shifts materially from what the model saw during training, the model's learned relationships may no longer hold even before the prediction error becomes visible.

Retraining trigger:
When any monitoring signal breaches a defined threshold — e.g. RMSE exceeds 1.5× the baseline test error, or PSI flags a significant feature drift — an automated alert triggers a retraining job. The retrained model is validated on a recent holdout window before replacing the production model, ensuring no regression in performance.