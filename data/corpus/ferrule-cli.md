# Ferrule CLI Reference

## Publishing messages

Publish with `ferrule pub <queue> --file payload.json`. The maximum message size is 1 MiB. Larger messages are rejected with error code E413.

## Consuming messages

Consume with `ferrule sub <queue> --group <name>`. Consumers that share a group name split the queue between them. The prefetch count defaults to 32 and can be changed with `--prefetch`.

## Acknowledgements

A consumer must acknowledge each message within the visibility timeout of 30 seconds, otherwise the message is redelivered. Change the timeout with `--ack-timeout`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 2 | usage error |
| 3 | broker unreachable |
| 4 | authentication failed |
| 5 | message rejected |
