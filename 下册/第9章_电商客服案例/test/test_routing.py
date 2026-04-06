import pytest
from state import AgentState, DialogContext
from graph import route_after_coordinator

# Mock AgentState generator
def create_mock_state(intent: str, sentiment: str = "neutral") -> AgentState:
    return {
        "dialog_context": {
            "intent": intent,
            "sentiment": sentiment,
            "customer_id": "test_user",
            "order_id": None
        },
        "messages": [], # Mock message list if needed
        "customer_info": {},
        "business_data": {}
    }

def test_route_presales():
    """Test routing to PreSales for consultation"""
    state = create_mock_state(intent="consult")
    route = route_after_coordinator(state)
    assert route == "presales"

def test_route_aftersales_refund():
    """Test routing to AfterSales for refund"""
    state = create_mock_state(intent="refund")
    route = route_after_coordinator(state)
    assert route == "aftersales"

def test_route_aftersales_order_query():
    """Test routing to AfterSales for order query"""
    state = create_mock_state(intent="order")
    route = route_after_coordinator(state)
    assert route == "aftersales"

def test_route_complaint():
    """Test routing to Complaint agent"""
    state = create_mock_state(intent="complaint")
    route = route_after_coordinator(state)
    assert route == "complaint"

def test_route_negative_sentiment_escalation():
    """Test rule that negative sentiment goes to Complaint (or Human)"""
    # Even if intent is 'consult', negative sentiment should override or route to complaint
    # In our graph.py implementation: if sentiment == "negative" -> "complaint"
    state = create_mock_state(intent="consult", sentiment="negative")
    route = route_after_coordinator(state)
    assert route == "complaint"

def test_route_unknown_fallback():
    """Test fallback logic (usually PreSales or Coordinator)"""
    state = create_mock_state(intent="unknown")
    route = route_after_coordinator(state)
    # Based on graph.py: "默认/兜底 -> 售前"
    assert route == "presales"
