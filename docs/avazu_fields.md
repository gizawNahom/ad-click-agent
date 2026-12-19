# Avazu fields

Table `ctr`: a 1% sample of the Avazu mobile ad click data. One row is one ad impression.

## click
`click` is 1 if the ad was clicked and 0 if not. It is the target. The click rate is AVG(click). Overall it is about 17%.

## id
`id` is the impression id, stored as text. It is unique per impression. predict_ctr takes this id.

## hour
`hour` is the time of the impression as YYMMDDHH, stored as a number. Example: 14102100 is 2014-10-21 at 00:00. The data covers days 21 to 30 of October 2014. The data is ordered by time, so always split by time and never randomly.

## site columns
`site_id`, `site_domain` and `site_category` describe the website that showed the ad. All three are anonymised hashes such as 'f028772b'. You cannot tell which real website they are. They are filled in for web traffic. For app traffic they hold a placeholder value. A "placement" means a site_id.

## app columns
`app_id`, `app_domain` and `app_category` describe the mobile app that showed the ad. All three are anonymised hashes. You cannot tell which real app they are. They are filled in for app traffic. For web traffic they hold a placeholder value.

## banner_pos
`banner_pos` is the position of the ad on the page. It is a small integer code. In this sample the values are 0, 1, 2, 3, 4, 5 and 7. Most impressions have 0 or 1. The data does not say what each code means. Do not guess.

## device columns
`device_id`, `device_ip` and `device_model` describe the device. They are anonymised hashes. `device_type` and `device_conn_type` are small integer codes for the kind of device and the type of connection. The data does not say what each code means. Do not guess.

## anonymised fields C1 and C14 to C21
`C1`, `C14`, `C15`, `C16`, `C17`, `C18`, `C19`, `C20` and `C21` are anonymised fields. Avazu did not publish what they mean. They are integer codes. Their meaning is unknown, so do not say what they stand for. They can still be used in a model or in a GROUP BY.

## revenue, cost and conversions
The table has no revenue, cost, price, spend, conversion or user columns. It cannot answer questions about money, profit, cost per click or conversion rate. Those questions cannot be answered from this data.
