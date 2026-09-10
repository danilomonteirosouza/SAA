from saa_xai.gates import ternary_gate
def test_ternary_gate_states(): assert [x.state for x in ternary_gate([.1,.5,.9],.2,.7)]==['release','explain_only','abstain']
