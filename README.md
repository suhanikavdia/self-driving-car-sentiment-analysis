# Self-Driving Car Sentiment Analysis

What do people say about self-driving cars on Twitter, and what worries them? This project classifies 981 tweets as positive, neutral or negative, then looks at what sets the negative ones apart.

## Results

**1. The final model clearly beats the baselines on unseen tweets.**

| Model | Macro F1 | Accuracy |
|---|---|---|
| Always "neutral" | 0.25 | 61% |
| Naive Bayes | 0.41 | 65% |
| **TF-IDF + VADER + logistic regression** | **0.63** | **69%** |

In cross-validation on the training tweets, the same model scores 0.58 and Naive Bayes 0.35.

**2. Negative tweets stand out for fears of misuse and job losses, not accidents.** Safety comes up in 13% of positive tweets and 10% of negative ones, because many people expect the cars to be safer than human drivers.

![Share of tweets that mention each theme, by sentiment](images/themes_by_sentiment.png)

**3. Most tweets are neutral (61%).** Positive tweets (24%) outnumber negative ones (14%).

## Approach

1. **Clean** the text and repair damaged apostrophes, so "can't" doesn't become "can"
2. **Group repeated tweets**, so copies never appear in both training and test data
3. **Compare six models** with repeated cross-validation, using macro F1 because the classes are unbalanced
4. **Test** the best model once on 20% held-out tweets, with bootstrap intervals
5. **Find topics** with NMF, and compare six themes across sentiments with Fisher's exact test

![Cross-validated macro F1 by model](images/model_comparison.png)

## Run it

```bash
pip install -r requirements.txt
jupyter notebook self_driving_car_sentiment.ipynb
```

Download `train.csv` from [Kaggle](https://www.kaggle.com/c/twitter-sentiment-analysis-self-driving-cars/overview) into the `data` folder first.

## Limitations

- The dataset is small, with only 140 negative tweets, so scores can shift with a different sample (95% interval for the final macro F1: 0.54 to 0.70).
- The tweets react to the news of one period and don't represent the general public.
- Theme word lists were written after reading the tweets, so those findings are exploratory.

## Tools

Python, scikit-learn, VADER, pandas, SciPy, seaborn

## Credits

Based on a team project for CIS 9665 (Applied Natural Language Processing) at Baruch College, Fall 2024, by Sanjida Nahar Bristy, Shrinija Kummari, Suhani Kavdia and Paul Timofeev.
