# Ad metrics glossary

## Impression
An impression is one time an ad is shown. In table `ctr`, one row is one impression.

## Click
A click is when the person taps or clicks the ad. In table `ctr`, `click` is 1 for a click and 0 for no click.

## CTR
CTR is click-through rate: clicks divided by impressions. In `ctr` it is AVG(click). It is a fraction. 0.17 means 17%.

## CPM
CPM is cost per mille: the price an advertiser pays for 1,000 impressions. Table `ctr` has no cost column, so CPM cannot be computed from it.

## CPC
CPC is cost per click: the price an advertiser pays for one click. It equals total cost divided by clicks. Table `ctr` has no cost column, so CPC cannot be computed from it.

## CVR
CVR is conversion rate: the share of clicks that lead to a conversion, such as a purchase or an install. Table `ctr` records clicks only, with no conversions, so CVR cannot be computed from it.

## CPA
CPA is cost per acquisition: total cost divided by conversions. Table `ctr` has no cost and no conversions, so CPA cannot be computed from it.

## Placement
In this project a placement is a site_id: the place where an ad is shown.

## AUC
AUC is a score for how well a model ranks clicks above non-clicks. 0.5 is random and 1.0 is perfect. The click model here gives a ranking score, not an exact probability.
