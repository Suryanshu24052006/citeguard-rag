# Live deployment test

Target: https://citeguard-rag-xjrp.onrender.com  
Run: 2026-12-25 06:56 UTC · 25 golden questions over HTTP

| Metric | Value |
|---|---|
| Refusal accuracy | 96% |
| Citation accuracy | 100% |
| Latency p50 / p95 | 4003 ms / 4498 ms |
| Mean tokens/query | 477 |
| Generator | ExtractiveGenerator |

| ID | Question | Expected | Got | OK | Top score | Latency (ms) |
|---|---|---|---|---|---|---|
| q01 | Where does Ferrule look for its config file? | answer | answered | ✅ | 0.999 | 4284 |
| q02 | Which environment variable overrides the config file path? | answer | answered | ✅ | 1.000 | 4022 |
| q03 | What is the default broker listen address? | answer | answered | ✅ | 0.999 | 4086 |
| q04 | What is the default connect timeout for the broker? | answer | answered | ✅ | 0.999 | 3898 |
| q05 | How many times is a failed delivery retried by default? | answer | answered | ✅ | 1.000 | 4104 |
| q06 | What is the maximum backoff delay between retries? | answer | answered | ✅ | 0.994 | 3902 |
| q07 | How much jitter is applied to retry delays? | answer | answered | ✅ | 0.995 | 4498 |
| q08 | Where do messages go after all retry attempts fail? | answer | answered | ✅ | 0.993 | 3805 |
| q09 | How long are dead-lettered messages kept? | answer | answered | ✅ | 1.000 | 4542 |
| q10 | How do I replay messages from the DLQ? | answer | answered | ✅ | 0.997 | 3748 |
| q11 | What is the minimum TLS version Ferrule supports? | answer | answered | ✅ | 0.999 | 4201 |
| q12 | What happens if I set tls.verify to false? | answer | answered | ✅ | 0.991 | 4001 |
| q13 | What is the default log level? | answer | answered | ✅ | 0.699 | 3715 |
| q14 | What is the largest message I can publish? | answer | answered | ✅ | 0.994 | 3888 |
| q15 | What is the default prefetch count for consumers? | answer | answered | ✅ | 0.999 | 4100 |
| q16 | How long does a consumer have to ack a message before redelivery? | answer | answered | ✅ | 0.999 | 4193 |
| q17 | What does exit code 4 mean? | answer | answered | ✅ | 0.998 | 3702 |
| q18 | On which port are Prometheus metrics exposed? | answer | answered | ✅ | 1.000 | 4003 |
| q19 | Can I do a rolling upgrade from 2.3 to 2.5? | answer | answered | ✅ | 0.995 | 4104 |
| q20 | How do I fix E_LEASE_EXPIRED errors? | answer | answered | ✅ | 0.997 | 3899 |
| q21 | Is there an official Helm chart for deploying Ferrule on Kubernetes? | refuse | refused | ✅ | 0.003 | 4397 |
| q22 | How much does a Ferrule enterprise license cost? | refuse | refused | ✅ | 0.002 | 3991 |
| q23 | How do I migrate topics from Apache Kafka to Ferrule? | refuse | refused | ✅ | 0.118 | 4103 |
| q24 | Does Ferrule support message priorities? | refuse | answered | ❌ | 0.933 | 3807 |
| q25 | What is the capital of Australia? | refuse | refused | ✅ | 0.000 | 3895 |
