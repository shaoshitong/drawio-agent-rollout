"""Extra thinking-stage check, independent of the phase of the streamed prefix.
Never run on an IR answer. Native detector stays in force.
"""


def exact_period(text, cap=8192):
    if len(text) < 120 or "</think>" in text or not text[-120:].strip():
        return 0
    n = len(text)
    # A suffix of 24 chars also covers short motifs. Overlaps are valid.
    key = text[-24:]
    lo = n - 24 - min(cap, n // 5)
    end = n - 1
    i = text.rfind(key, lo, end)
    while i >= lo:
        p = n - 24 - i
        span = max(5 * p, 120)
        if text[-span:-p] == text[-span + p :]:
            return p
        i = text.rfind(key, lo, i + 23)
    return 0


def test():
    for w in ("A", "xyz", "xyz314159", "ABCDE" + "." * 48, "A1" + "B" * 125 + "Z", "A1" + "B" * 7999 + "Z"):
        s = w * ((120 // len(w)) + 7)
        for j in range(0, min(len(w), 73)):
            assert exact_period("unrelated " + s[j:]) == len(w)
        assert not exact_period(s + "</think>")
        if len(w) > 30:
            assert not exact_period(w * 4)
            assert not exact_period("reasoning: " + w * 4 + w[:-1] + "9")
    assert not exact_period((" " * 128))
    assert not exact_period("".join("V %05d (21,20)" % i for i in range(1000)))
    assert not exact_period("".join("系列 %05d (21,20)" % i for i in range(1000)))


if __name__ == "__main__":
    test()
