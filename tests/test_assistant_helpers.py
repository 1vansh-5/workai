from agrivision_m1.knowledge import tokens
def test_tokens_remove_common_words():
 assert "rice" in tokens("Rice leaves show brown spots")
 assert "leaves" not in tokens("Rice leaves show brown spots")
