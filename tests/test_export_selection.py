from prereg.draw_equations import draw


def test_tier_draw_targets_guide_counts():
    rows=[]
    for tier,n in (("easy",10),("medium",12),("hard",7)):
        rows.extend({"srsd_id":f"{tier}_{i:02d}","tier":tier,"eligible":"true"} for i in range(n))
    result=draw(rows,2026)
    assert result["counts"]["easy"]["dev_selected"]==2
    assert result["counts"]["medium"]["dev_selected"]==2
    assert result["counts"]["hard"]["dev_selected"]==1
    assert result["counts"]["easy"]["test_selected"]==8
    assert result["counts"]["medium"]["test_selected"]==10
    assert result["counts"]["hard"]["test_selected"]==6
