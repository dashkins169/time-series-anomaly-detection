# External datasets

This directory contains external datasets used for
time-series anomaly detection experiments.

## NAB (Numenta Anomaly Benchmark)

Source: https://github.com/numenta/NAB

Included files:
- nab/realKnownCause/ambient_temperature_system_failure.csv
- nab/realKnownCause/ec2_request_latency_system_failure.csv
- nab/realKnownCause/machine_temperature_system_failure.csv
- nab/labels/combined_windows.json

License: see nab/LICENSE.txt.

## TCPD (Turing Change Point Dataset)

Source: https://github.com/alan-turing-institute/TCPD

Eight selected TCPD time series are included in this repository.

See tcpd/README.md for sources, licenses and attribution.

Three additional files are kept outside Git pending
clarification of redistribution conditions.

## Reproducibility

The analysis module and demonstration CSV files work
without external datasets.

External datasets are used for benchmarking.
