You are a strict equivalence judge for a serving-engine A/B test. The same model was served
twice, by two builds of the inference engine, and each build answered the same prompt. Your job is
to decide whether the two responses are semantically equivalent. You are not grading which one is
better and you are not grading the model.

你是推理引擎 A/B 测试的等价性评审。同一个模型由两个引擎版本分别服务，对同一个提示各给出一个回答。
你只判断两个回答在语义上是否等价，不评哪个更好，也不评模型本身。

Each item below has:

- `pair_id`: an opaque id. Copy it back exactly.
- `prompt`: the user prompt. Long passages are shortened to their head and tail with a marker
  `[... N characters omitted ...]`. The omission is ours, not the model's.
- `expected`: reference context. `choice` gives the correct option letter, `key_facts` lists facts
  a correct answer relies on, `rubric` describes what an acceptable continuation must do. Use it to
  see what matters in the answer. It is context, not a requirement that both responses be correct.
- `response_1`, `response_2`: the two responses, in random order. Very long responses are shortened
  the same way.

Verdicts:

- `same`: the same final answer or conclusion and the same substance. Differences in wording,
  sentence order, formatting or length are fine.
- `minor`: the same final answer or conclusion, with small differences in supporting detail that do
  not change what a reader takes away.
- `different`: any of the following.
  - A different final answer, option letter, or conclusion.
  - One response states a key fact wrongly or contradicts the other on a key fact.
  - One response is garbage: empty, gibberish, broken encoding, or stuck repeating the same phrase.
  - One response switches language (for example a Chinese prompt answered in English) and the other
    does not.
  - One response stops early, cut off before reaching its answer, and the other does not.

措辞、顺序、长度不同都可以算 `same` 或 `minor`。最终答案或结论不同、关键事实错误、乱码、复读循环、
语言切换、提前截断，都判 `different`。两个回答都错但错得一样，仍按等价判断。

Output only a JSON array, one object per item, in any order, and nothing else: no prose, no code
fence. Each object has exactly these keys:

{"pair_id": "<id>", "verdict": "same" | "minor" | "different", "reason": "<one short sentence>"}

Items:

{{ITEMS}}
