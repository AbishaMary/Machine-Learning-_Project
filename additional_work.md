# Post-processing ensemble forecasts: my additional work

Abisha · December 29, 2026

## Summary

I reproduced the neural network of Rasp and Lerch (2018) with a test CRPS of 0.779 on 2016 (paper: 0.78; lower is better), then added checks on its forecasts and compared other approaches. **My experiments did not produce a clear improvement on the original network.** The main additions are a better understanding of where it errs and evidence that it holds up against other methods.

## Starting point

The task is to turn a 50-member ECMWF ensemble forecast of 2 m temperature, 48 hours ahead at German stations, into a calibrated probability forecast. The network predicts a mean and a standard deviation for each station and day, and is trained by minimising CRPS. I used the authors’ replication notebook and prepared data. To run it with a newer Keras, I flattened the targets inside the loss function.

## What I added

### Calibration check on 2016

| Measure | Result | Ideal |
| :-- | :-: | :-: |
| Mean error (observed minus forecast) | -0.15 °C | 0 |
| Mean PIT | 0.474 | 0.5 |
| Coverage of central 90% range | 89.9% | 90% |

The width of the forecasts is about right. There is a slight warm bias.

### Bias analysis

- For a single model, the mean error was 0.01 °C on the training data and -0.16 °C on 2016.
- The bias varied by month and was largest in January, August and September.
- The raw ensemble’s own monthly bias in 2016 differed from 2007–2015. This likely contributes, but the analysis does not separate the effects of weather and forecast model changes.

## Attempts to improve the model

These were trained on 2007–2014 and validated on 2015. Each score is the average of three runs.

| Experiment | CRPS (2015) | Result |
| :-- | :-: | :-- |
| Original network | 0.843 | Baseline |
| Added season inputs | 0.843 | No meaningful change |
| Early stopping | 0.844 | No meaningful change |
| Quantile network (99 quantiles) | 0.840 | Marginal gain |

The best stopping points were 16, 19 and 17 epochs, close to the original 15. The quantile network changed two things at once: it dropped the bell-curve assumption and predicted the correction to the ensemble mean. Its small gain cannot be credited to either one, and its CRPS is approximate.

## Comparison with other models

All models were scored on 2015 with my comparison script.

| Model | CRPS (2015) |
| :-- | :-: |
| Neural network | 0.835 |
| LightGBM | 0.855 |
| Gradient boosting | 0.867 |
| Random forest | 0.892 |
| Linear regression | 1.047 |
| EMOS (global) | 1.072 |
| Raw ensemble | 1.242 |

The neural network scored best. The comparison is not perfectly even: the regression and tree models split 2007–2014 between estimating the mean and the uncertainty, use simpler station information and are untuned. The network’s 0.835 here also differs from 0.843 above; the two scripts are not identical and I have not checked the cause.

## Conclusion

I keep the original network as the final model. It is simple, performed best in the comparison and reproduces the published result.

## Limitations and next steps

- I have examined 2016 in detail, so it is no longer a fully unseen test for further changes.
- Give every model the same training data and tune the tree models.
- Separate the two changes in the quantile experiment.
- Test whether training on recent data reduces the bias.
