"""A fake judge CLI: argv = [python, judge.py, MODE, STATE_FILE, ..., PROMPT].

ok: every pair "same", in a code fence. answer: "same" iff both responses are non-empty and end
with the same last line. garbage: prose, never JSON. flaky: garbage on the first call only.
drop: omits the first pair. STATE_FILE counts calls.
"""
import textwrap

FAKE_JUDGE = textwrap.dedent("""\
    import json, os, sys
    mode, state, prompt = sys.argv[1], sys.argv[2], sys.argv[-1]
    items = json.loads(prompt[prompt.rindex("Items:") + len("Items:"):])
    n = int(open(state).read() or 0) if os.path.exists(state) else 0
    open(state, "w").write(str(n + 1))

    def verdict(item):
        if mode != "answer":
            return "same"
        a, b = item["response_1"].strip(), item["response_2"].strip()
        return "same" if a and b and a.splitlines()[-1] == b.splitlines()[-1] else "different"

    out = [{"pair_id": i["pair_id"], "verdict": verdict(i), "reason": "r"} for i in items]
    if mode == "garbage" or (mode == "flaky" and n == 0):
        print("I think they are the same.")
    elif mode == "drop":
        print(json.dumps(out[1:]))
    elif mode == "ok":
        print("```json\\n" + json.dumps(out) + "\\n```")
    else:
        print(json.dumps(out))
    """)
