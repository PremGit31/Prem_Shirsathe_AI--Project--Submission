# Employee Sentiment Analysis

An end-to-end Python project that analyzes email communication using Natural Language Processing (NLP), exploratory data analysis, monthly sentiment scoring, rolling-window flight-risk rules, and Linear Regression.

> **Data handling:** The input contains email sender identifiers and message content. Keep the raw dataset and any outputs containing identifiable sender information in a private repository unless you have explicit permission to publish them. This README uses anonymized sender labels in its result summaries.

## Project Objectives

1. Classify each email as **Positive**, **Negative**, or **Neutral**.
2. Explore sentiment distribution, email activity, and changes over time.
3. Calculate a monthly sentiment score for each sender.
4. Rank the three highest-scoring and three lowest-scoring senders for each month.
5. Identify senders with at least four negative emails in any rolling 30-day period.
6. Train and evaluate a Linear Regression model to estimate monthly sentiment scores.

## Dataset

The supplied CSV contains four columns:

| Column | Description |
|---|---|
| `Subject` | Email subject |
| `body` | Email message content |
| `date` | Email date |
| `from` | Sender identifier |

Dataset summary after preprocessing:

| Measure | Result |
|---|---:|
| Original records | 2,191 |
| Records classified | 2,190 |
| Unique sender identifiers | 10 |
| Missing values in original columns | 0 |
| Exact duplicate rows | 0 |
| Date range | 1 Jan 2010 – 31 Dec 2011 |
| Months represented | 24 |

One record had no usable combined subject/body text and was excluded from sentiment classification. The `from` field is used as the sender identifier because the dataset does not provide a separate employee ID. Sender status as an employee is not independently verified.

## Methodology

### 1. Data preprocessing

- Parse the email date into a datetime value.
- Normalize sender identifiers.
- Decode quoted-printable fragments and HTML entities.
- Remove HTML tags and normalize whitespace.
- Combine the subject and body for sentiment analysis.
- Exclude records with invalid essential fields or no usable text.

Quoted replies, forwarded content, and signatures are not automatically removed. They may affect predictions and should be considered when interpreting the results.

### 2. Sentiment classification

A pretrained three-class Transformer model is used:

`lxyuan/distilbert-base-multilingual-cased-sentiments-student`

The model assigns one of three labels to each email:

| Label | Numerical score |
|---|---:|
| Positive | +1 |
| Negative | -1 |
| Neutral | 0 |

The model is a general-purpose sentiment classifier, not a workplace-engagement model. Predictions are automated and are not equivalent to human-verified employee sentiment.

### 3. Exploratory data analysis

The notebook examines overall sentiment counts and percentages, monthly email volume, monthly sentiment distribution, email activity and sentiment composition by sender, and message length and word-count statistics.

### 4. Monthly sentiment scoring and ranking

For each sender and calendar month:

`Monthly Sentiment Score = Sum of the scores of that sender's emails in that month`

Positive rankings are sorted by score in descending order. Negative rankings are sorted in ascending order, so the most negative score appears first. Ties are resolved alphabetically by sender identifier. Months are represented as year-month periods so that the same month in different years is not combined.

### 5. Rolling 30-day flight-risk rule

A sender is flagged when **four or more emails classified as Negative occur within any rolling 30-day period**. This is a rule-based flag, not a verified prediction that someone intends to leave an organization.

### 6. Linear Regression

The model predicts the current sender-month sentiment score using:
- Number of emails in the month.
- Average words per email.
- Total words in the month.
- Previous month's sentiment score for the same sender.

A chronological train/test split is used. Current-month sentiment counts are not used as predictors because they would reveal information used to calculate the target score.

## Results

### Overall sentiment distribution

| Predicted sentiment | Emails | Percentage |
|---|---:|---:|
| Positive | 1,703 | 77.76% |
| Negative | 444 | 20.27% |
| Neutral | 43 | 1.96% |
| **Total** | **2,190** | **100%** |

Positive is the most frequently predicted class in this dataset. These are model-generated labels and should not be interpreted as a direct measurement of employee morale.

### Highest overall net sentiment scores

For this summary, each sender's net score is the sum of their message-level scores across the complete dataset. Sender labels below are anonymized; the corresponding identifiers are available in the private analysis outputs.

| Overall rank | Anonymized sender | Overall net score |
|---:|---|---:|
| 1 | Sender 07 | +174 |
| 2 | Sender 04 | +148 |
| 3 | Sender 05 | +138 |

**Important:** These are full-period aggregate rankings. The notebook separately produces the required top-three positive and top-three negative rankings for each individual month.

### Lowest monthly sentiment scores

The lowest monthly score observed was **-2**, recorded for one sender in August 2010. Other negative monthly scores reached **-1**. The monthly ranking tables in the notebook contain the sender-level details for every month in which a negative monthly score occurred.

No sender had a negative *overall net score* across the full two-year period. Therefore, a full-period bottom-three negative ranking would be misleading; the meaningful negative results are the month-by-month rankings.

### Flight-risk flags

All **10 of the 10 sender identifiers** met the project's rolling 30-day threshold at least once.

| Anonymized sender | First qualifying window end | Maximum negative emails in 30 days |
|---|---|---:|
| Sender 06 | 6 Feb 2010 | 6 |
| Sender 05 | 22 Feb 2010 | 5 |
| Sender 04 | 6 Mar 2010 | 6 |
| Sender 03 | 11 Mar 2010 | 7 |
| Sender 09 | 22 Apr 2010 | 6 |
| Sender 02 | 4 May 2010 | 7 |
| Sender 10 | 13 May 2010 | 8 |
| Sender 07 | 9 Jul 2010 | 7 |
| Sender 01 | 6 Aug 2010 | 5 |
| Sender 08 | 4 Oct 2010 | 8 |

A flag only indicates that the defined count threshold was met. It does not establish intent to resign or justify employment action. The high flag rate also warrants reviewing the classifier's predictions and the suitability of the threshold.

### Linear Regression evaluation

The modeling dataset contained 230 sender-month observations from 10 senders across 23 months. The chronological split used 180 training observations (February 2010–July 2011) and 50 test observations (August–December 2011).

| Metric | Linear Regression | Mean baseline |
|---|---:|---:|
| MAE | 1.4912 | 3.1524 |
| MSE | 4.2576 | 14.8626 |
| RMSE | 2.0634 | 3.8552 |
| R² | 0.7131 | — |

On this chronological test split, Linear Regression had lower MAE and RMSE than the training-mean baseline. The test R² was 0.7131. These results are exploratory and should be interpreted cautiously because the dataset is small and the target itself is derived from automated sentiment predictions.

## Key Insights and Recommendations

- Positive sentiment was the most common predicted class, accounting for 77.76% of classified emails.
- Sentiment should be monitored at the sender-month level rather than relying only on an overall average, because negative months can be hidden by positive scores in other months.
- The rolling 30-day rule flagged every sender at least once. Review the underlying negative messages and validate model labels before drawing conclusions.
- The regression model performed better than the mean baseline on the held-out period, but additional data and human-verified labels are needed before making stronger predictive claims.
- For a more reliable workplace analysis, create a manually reviewed, representative sentiment-labeled sample and evaluate precision, recall, and F1-score.
- Do not use automated sentiment labels or flight-risk flags as the sole basis for decisions about employees.

## Repository Structure

```text
Employee-Sentiment-Analysis/
│
├── Employee_Sentiment_Analysis.ipynb
├── README.md
├── visualizations/
│   ├── sentiment_distribution.png
│   ├── monthly_email_volume.png
│   ├── monthly_sentiment_trends.png
│   ├── email_volume_by_sender.png
│   ├── monthly_employee_rankings.png
│   ├── flight_risk_analysis.png
│   ├── regression_actual_vs_predicted.png
│   └── regression_residuals.png
│
└── output/
    ├── labeled_emails.csv
    ├── monthly_scores.csv
    ├── top_positive_by_month.csv
    ├── top_negative_by_month.csv
    ├── flight_risk_summary.csv
    ├── flight_risk_flagged_only.csv
    ├── regression_test_predictions.csv
    ├── regression_metrics.csv
    ├── regression_coefficients.csv
    └── project_summary.json
```

The notebook creates the `visualizations/` and `output/` contents when all cells are run successfully. Do not commit raw emails or identifiable outputs to a public repository without authorization.

## How to Run

### Google Colab

1. Open `Employee_Sentiment_Analysis.ipynb` in Google Colab.
2. Select a GPU runtime if available (optional, but may speed up model inference).
3. Run the notebook from top to bottom.
4. Upload the supplied `test(in).csv` file when prompted.
5. Allow the pretrained Transformer model to download on the first run.
6. Review the predictions and generated tables, then download the output files.

### Dependencies

The notebook uses Python 3, pandas, numpy, matplotlib, seaborn, transformers, accelerate, torch, and scikit-learn.

## Limitations

- The sentiment model is general-purpose and may misinterpret workplace context, sarcasm, quoted replies, forwarded content, or mixed sentiment.
- No human-labeled ground-truth dataset is supplied, so classification accuracy cannot be established from this dataset alone.
- The sender field is an email address, not a verified employee ID.
- The dataset contains only 10 sender identifiers and 2,190 classifiable messages.
- The regression evaluation is based on a limited chronological test period.
- Flight-risk flags are threshold-based indicators, not predictions of actual resignation.

## License and Data Use

No license is specified for the supplied dataset or this analysis. Obtain permission and follow the dataset provider's terms before redistributing either. Keep sensitive input data and identifiable analysis outputs private unless sharing is explicitly authorized.
