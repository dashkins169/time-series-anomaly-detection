# TCPD — Turing Change Point Dataset

Source: https://github.com/alan-turing-institute/TCPD

This directory contains a selected subset of TCPD time series
used for change-point detection experiments.

## Included datasets

| Dataset | License / terms | Original source |
|---|---|---|
| bank | MIT | TCPD; G.J.J. van den Burg |
| brent_spot | Public domain | U.S. Energy Information Administration |
| co2_canada | CC BY 4.0 | Gapminder |
| construction | U.S. Census redistribution permitted | U.S. Census Bureau |
| gdp_argentina | CC BY 4.0 | World Bank |
| gdp_croatia | CC BY 4.0 | World Bank |
| jfk_passengers | CC0 | New York State |
| well_log | MIT | Alan Turing Institute / bocpdms |

The datasets were obtained from TCPD in JSON format.
No additional transformations were made to these JSON files
by this project.

## Attribution and licenses

Gapminder:
Free data from www.gapminder.org.
License: https://creativecommons.org/licenses/by/4.0/

World Bank:
GDP data for Argentina and Croatia.
License: https://creativecommons.org/licenses/by/4.0/

U.S. Energy Information Administration:
Brent spot price data, public domain.

U.S. Census Bureau:
Private construction spending data.

New York State:
JFK passenger traffic data, CC0.

bank:
MIT license in licenses/bank-LICENSE.

well_log:
MIT license in licenses/well_log-LICENSE.

Original dataset descriptions and source details:
https://github.com/alan-turing-institute/TCPD/tree/master/datasets

## Not redistributed

The following files remain local pending clarification
of their redistribution conditions:

- datasets/centralia/centralia.json
- datasets/nile/nile.json
- annotations.json

They can be obtained separately using the official
TCPD repository and its documented download procedure.

## Citation

Van den Burg, G. J. J., and Williams, C. K. I. (2020).
An Evaluation of Change Point Detection Algorithms.
https://arxiv.org/abs/2003.06222
