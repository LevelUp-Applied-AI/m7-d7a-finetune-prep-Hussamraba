# Calibration Analysis

## Reliability diagram interpretation

The reliability diagram shows how close the model confidence is to its real accuracy. In a well-calibrated model, the bars should stay close to the diagonal line. In my result, the higher-confidence buckets showed stronger accuracy than the lower-confidence buckets, but the model was not perfectly calibrated.

For example, if the 0.7–0.8 confidence bucket has lower accuracy than its confidence level, that means the model is over-confident in that range. If a bucket has accuracy higher than confidence, that means the model is under-confident.

## Expected Calibration Error

The Expected Calibration Error was:

**ECE = PUT_YOUR_ECE_VALUE_HERE**

This value measures the average gap between model confidence and actual accuracy across confidence buckets. A lower ECE means the model confidence is more trustworthy. A higher ECE means the model may sound more confident than it should, which can be risky in production.

## A specific calibration pattern

One pattern I noticed is that the model tends to be more confident on clear sentiment examples and less reliable on uncertain or mixed reviews. This likely happened because the model was fine-tuned on labeled review data where many examples have obvious sentiment, while borderline reviews can contain both positive and negative language.

## A proposed engineering action

In production, I would add threshold-based abstention. If the model confidence is below a chosen threshold, such as 0.70, the system should avoid making an automatic decision and instead send the review to a human or a safer fallback process. I would also consider temperature scaling to improve calibration before deployment.