import pytest
from nodes.presales import tools as presales_tools
from nodes.aftersales import tools as aftersales_tools
from nodes.complaint import tools as complaint_tools

def get_tool_names(tools_list):
    return [t.name for t in tools_list]

def test_presales_permissions():
    """Verify PreSales only has read-only/consult tools"""
    names = get_tool_names(presales_tools)
    assert "lookup_policy" in names
    # MUST NOT HAVE refund capability
    assert "process_refund" not in names
    assert "query_order" not in names

def test_aftersales_permissions():
    """Verify AfterSales has full order powers"""
    names = get_tool_names(aftersales_tools)
    assert "query_order" in names
    assert "process_refund" in names
    assert "lookup_policy" in names

def test_complaint_permissions():
    """Verify Complaint agent tools"""
    names = get_tool_names(complaint_tools)
    # Currently only lookup_policy is assigned in our implementation
    assert "lookup_policy" in names
    # Should not process refund directly (requires AfterSales or Human)
    assert "process_refund" not in names
