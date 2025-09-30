# paper_template/tests/test_metrics.py
from paper_template.utils.dose import emit_canonical_dose_lines

def test_emit_canonical_dose_lines_q12h_bid():
    gold = [{"dose":"875 mg","unit":"mg","freq":"every 12 hours (twice daily)"}]
    freq_aliases = {"every 12 hours":"q12h","twice daily":"bid","q12h":"q12h","bid":"bid"}
    s = emit_canonical_dose_lines(gold, freq_aliases)
    assert "875 mg" in s
    assert "q12h" in s or "bid" in s
