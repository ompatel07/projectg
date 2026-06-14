"""Live test of the LLM intent gate. Hits OpenRouter via the
configured backend; pass = it agrees with the user's expected
labels for the three examples named in the spec.

Run: python test_intent_classifier.py
"""
from __future__ import annotations

import os
import sys

# Load .env so OPENROUTER_API_KEY is present.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"),
                override=False)
except Exception:
    pass


def _g(s): return f"\033[32m{s}\033[0m"
def _r(s): return f"\033[31m{s}\033[0m"


CASES = [
    # User-specified test set
    ("dont get me started",                 False),  # conversation
    ("open whatsapp message Om",            True),   # action
    ("I'm bored talk to me",                False),  # conversation
    # Additional sanity cases — common banter that used to trip
    # the regex gate
    ("what's up",                            False),
    ("roast me harder",                      False),
    ("send help",                            False),  # idiom
    ("you played me",                        False),  # idiom
    ("let's go",                             False),
    # Concrete actions
    ("play despacito on youtube",            True),
    ("send 'on my way' to Sara on whatsapp", True),
    ("search for python documentation",      True),
    ("open gmail",                           True),
]


from brain import _classify_action_intent


fails = []
print("Running LLM intent classifier against the live backend...\n")
for text, want_action in CASES:
    got = _classify_action_intent(text)
    label_want = "ACTION" if want_action else "conversation"
    label_got  = "ACTION" if got else "conversation"
    if got == want_action:
        print(f"  {_g('PASS')}  {text!r:48s} -> {label_got}")
    else:
        print(f"  {_r('FAIL')}  {text!r:48s} "
              f"-> got {label_got}, wanted {label_want}")
        fails.append((text, label_got, label_want))

print()
if fails:
    print(_r(f"{len(fails)} / {len(CASES)} miss(es). The classifier's "
            f"borderline calls are model-dependent — adjust the system "
            f"prompt examples if any of these look critical."))
    sys.exit(1)
print(_g(f"ALL {len(CASES)} cases agree with expected labels."))
