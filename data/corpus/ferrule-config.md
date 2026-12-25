# Ferrule Configuration

Ferrule is a lightweight message broker. This page documents every configuration key.

## Config file location

Ferrule reads `ferrule.toml` from the current directory first, then from `$XDG_CONFIG_HOME/ferrule/`. You can override the path with the `--config` flag or the `FERRULE_CONFIG` environment variable.

## Broker settings

The `broker.url` key sets the listen address and defaults to `tcp://127.0.0.1:7420`. The `broker.connect_timeout_ms` key defaults to 5000 milliseconds.

```toml
[broker]
url = "tcp://0.0.0.0:7420"
connect_timeout_ms = 5000
```

## Retry policy

Failed deliveries are retried up to `retry.max_attempts` times, which defaults to 5. Backoff is exponential with a base of 200 ms and is capped at 30 seconds. Each delay has random jitter of plus or minus 20 percent.

## Dead-letter queue

After `retry.max_attempts` is exhausted, the message is moved to a queue named `<queue>.dlq`. Dead-lettered messages are retained for 14 days. Run `ferrule dlq replay <queue>` to move them back to the original queue.

## TLS

Set `tls.ca_file`, `tls.cert_file` and `tls.key_file` to enable TLS. The minimum supported protocol version is TLS 1.2. Setting `tls.verify = false` disables certificate verification and logs a warning at startup; use it only for local development.

## Environment variables

| Variable | Overrides | Default |
|---|---|---|
| FERRULE_CONFIG | config file path | unset |
| FERRULE_LOG_LEVEL | log.level | info |
| FERRULE_DATA_DIR | storage.data_dir | ./ferrule-data |
