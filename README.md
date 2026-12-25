# Retention decision lab: who should get the offer?

**Problem:** most churn projects end with "contact the customers most likely to leave". But the riskiest customers are not always the ones an offer can keep.

This lab compares two rules for choosing whom to contact:

- **Churn risk:** who is most likely to leave?
- **Uplift:** who is most likely to stay *because of* the offer?

> **Everything here is simulated on purpose.** With real data, nobody can see what one customer would have done both with and without an offer. A simulation knows the right answer, so the rules can be marked fairly.

## Findings

**1. Uplift usually wins, but not always.** With a pilot of 10,000 customers and a moderate link between risk and response, it keeps 12 more customers per 1,000 contacted. When the riskiest customers are also the easiest to save, the plain churn model is better at every pilot size.

![By alignment](reports/by_alignment.png)

**2. If customers react alike, a small pilot makes uplift worse.** When the offer's effect differs by only 1 point between customers, uplift loses with 5,000 customers and leads only slightly with 10,000.

![By effect spread](reports/by_effect_spread.png)

**3. More data improves uplift, but not the churn-risk rule.** That rule answers a different question, so extra data does not fix it.

![Learning curve](reports/learning_curve.png)

## What I would do in a real campaign

1. Run a randomised pilot first. Without a control group, no rule can be checked.
2. Pilot under about 10,000 customers: start with churn risk, and treat uplift as an experiment.
3. Larger pilot: compare both rules on held-out customers, and switch only if uplift is clearly ahead.

The 10,000 figure comes from these simulated settings (10% churn, 2-point average effect). Rerun the lab with your own numbers.

## Method

- Each setting is repeated 40 times. Each pilot gives the offer to a random half.
- Both rules use logistic regression, so the comparison is about the question, not the algorithm. Uplift uses two models, one per group.
- Rules are scored by the true effect in their top 20%, on 40,000 new customers.

## Real data

[`src/real_data.py`](src/real_data.py) runs the same rules on a real telecom campaign, published by [Verhelst et al.](https://github.com/TheoVerhelst/Churn-Uplift-Dataset-Paper) (Orange Belgium). The data is not included here. In the authors' own benchmark, the plain churn model did best, which fits finding 2: effects were small and the pilot had about 12,000 customers.

## Run it

```bash
pip install -r requirements.txt
python src/experiment.py
python -m pytest tests
```

## Limitations

- Real customers do not follow a formula. The lab shows *when* a rule can work, not what your customers will do.
- Only one uplift method is tested. Others may need less data.
