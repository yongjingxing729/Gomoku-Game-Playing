from gomoku_ai.reward import RewardConfig, combine


def test_combine_linear():
    c = RewardConfig(w_quality=0.5, w_value_gain=0.5, w_potential=0.05,
                     w_regret=0.3, w_terminal=0.5)
    r = combine(1.0, 1.0, 1.0, -1.0, 1.0, c)
    expected = 0.5 * 1 + 0.5 * 1 + 0.05 * 1 + 0.3 * (-1) + 0.5 * 1
    assert abs(r - expected) < 1e-9


def test_quality_monotonic():
    c = RewardConfig()
    c.w_value_gain = 0.0
    c.w_potential = 0.0
    c.w_regret = 0.0
    c.w_terminal = 0.0
    assert combine(1.0, 0, 0, 0, 0, c) > combine(0.0, 0, 0, 0, 0, c)


def test_terminal_can_be_suppressed():
    """终局胜负可被压到 0 —— 证明奖励不是只认输赢。"""
    c = RewardConfig()
    c.w_terminal = 0.0
    assert combine(0, 0, 0, 0, 1.0, c) == 0.0


def test_regret_penalty_nonpositive():
    c = RewardConfig()
    c.w_quality = 0.0
    c.w_value_gain = 0.0
    c.w_potential = 0.0
    c.w_terminal = 0.0
    # regret 为负 → 奖励为负；regret 为 0 → 奖励为 0
    assert combine(0, 0, 0, -0.5, 0, c) < 0.0
    assert combine(0, 0, 0, 0.0, 0, c) == 0.0
