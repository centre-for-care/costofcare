# Fit individual synthetic controls

Stage 3 matches each carer to eligible never-carers using pre-care interviews and fits weights for the selected donors. It estimates individual and household income effects by weekly care hours and subgroup, including care setting and employment. It writes case-level observed incomes, synthetic incomes and their differences under `data/estimates/primary/` and `data/estimates/additional/` in the working directory. [Estimator and model specifications](fit_effects.py) · [Explore subgroup results](estimate_robustness.ipynb)
