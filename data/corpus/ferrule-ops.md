# Ferrule Operations Guide

## Metrics

Ferrule exposes Prometheus metrics on port 9464 at the `/metrics` path. The most useful series are `ferrule_queue_depth` and `ferrule_redeliveries_total`.

## Upgrading

Rolling upgrades are supported only between adjacent minor versions, for example from 2.3 to 2.4. Run `ferrule migrate --check` before upgrading to detect incompatible storage changes.

## Backup and restore

Create a consistent snapshot with `ferrule snapshot create --out <path>`. Restore it with `ferrule snapshot restore <path>`. The broker must be stopped before a restore.

## Log compaction

Storage is split into log segments of 256 MiB. Compaction runs on a segment once 50 percent of its records are tombstoned.

## Troubleshooting

The error `E_LEASE_EXPIRED` means a consumer exceeded its acknowledgement timeout. Increase `--ack-timeout` or lower `--prefetch` so each consumer holds fewer in-flight messages.

The error `E_BROKER_DOWN` is printed when the CLI cannot reach the broker; the process exits with code 3.
