from app import config
from app.main import AskReq


def test_long_history_is_trimmed_not_rejected():
    items = [
        {"role": "user" if i % 2 == 0 else "assistant", "text": f"m{i}"}
        for i in range(30)
    ]
    req = AskReq(video_id="dQw4w9WgXcQ", question="hi", history=items)
    assert len(req.history) == config.MAX_HISTORY
    assert req.history[-1].text == "m29"


def test_empty_history_is_fine():
    req = AskReq(video_id="dQw4w9WgXcQ", question="hi")
    assert req.history == []