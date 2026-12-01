import json
import pytest
from src.data.srsd_registry import load_registry, eligible_equations


def test_registry_rejects_missing_provenance(tmp_path):
    p=tmp_path/"r.json"
    p.write_text(json.dumps([{"srsd_id":"x"}]))
    with pytest.raises(ValueError): load_registry(p)


def test_registry_validates_dimension_and_expression(tmp_path):
    row={"srsd_id":"x","tier":"easy","expression":"x*y","variables":["x","y"],"lo":[1,1],"hi":[2,2],"valid_lo":[0,0],"valid_hi":[3,3],"distribution":["uniform","log"],"source":"official source","node_count":3}
    p=tmp_path/"r.json"; p.write_text(json.dumps([row]))
    loaded=load_registry(p)
    assert len(eligible_equations(loaded,25))==1


def test_selection_draw_is_deterministic_and_reports_shortfall():
    from prereg.draw_equations import draw
    rows=[]
    for tier,n in (("easy",10),("medium",12),("hard",7)):
        for i in range(n): rows.append({"srsd_id":f"{tier}_{i}","tier":tier,"eligible":"true"})
    a=draw(rows,123); b=draw(rows,123)
    assert a==b
    assert len(a["dev"])==5 and len(a["test"])==24 and a["complete"]
    short=draw(rows[:2],123)
    assert not short["complete"]
