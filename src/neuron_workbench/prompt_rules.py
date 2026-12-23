"""Extra verifier rules appended by config switches (span_checker, lean_checker, result_rule_prompt).

Plain examples for the public core: replace them with your own wording.
"""

SPAN_RULE = " Evidence passages are excerpts around each quotation, not whole sources."

CHECKER_RULE = " Judge every claim against the quotations listed under it."

RESULT_RULE = "Also return FAIL when the claim is not a result the source itself reports."
