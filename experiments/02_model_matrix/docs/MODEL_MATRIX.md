## Five-model Eval100 matrix

The formal matrix keeps the AHA Core v6 pipeline and all sampling, budget,
dataset, and Skill Bank settings fixed while changing only the OpenRouter model.

Start all five jobs:

~~~bash
python scripts/aha/run_eval100_model_matrix.py \
  --proxy-url http://127.0.0.1:17897
~~~

Only GPT-5-nano and Gemini-2.5-Flash-Lite receive the proxy environment. Qwen
and LLaMA use the server's direct network route. The proxy URL is a runtime
argument and is not stored in configs or provenance.

When the proxy runs on the operator machine at `127.0.0.1:7897`, create the
reverse tunnel before starting the matrix:

~~~bash
ssh -fN -R 17897:127.0.0.1:7897 <evaluation-server>
~~~

Keep that tunnel alive until both proxied experiments finish.

The client requests provider-enforced JSON Schema first. If a provider rejects
that schema specifically because its constraint graph is too complex, the same
call is retried without provider-side schema enforcement and remains protected
by the existing strict JSON parser and contract validation. This fallback is
counted as `schema_fallbacks` in call statistics.

Live metrics:

~~~bash
python scripts/aha/watch_eval100_model_matrix.py
~~~
